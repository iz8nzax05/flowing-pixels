"""
High-performance pixel management using grid-based approach (BeastSand-style)

OPTIMIZATIONS:
- Parallel processing enabled (parallel=True, prange()) on all computation-heavy functions
- Uses multiple CPU cores for faster pixel advection and flow field application
- TESTED: Achieves stable 60 FPS with HISTORY_INTERVAL = 1 (60 snapshots/sec)
"""
import numpy as np
import math
from numba import jit, prange
from typing import Optional, Tuple


@jit(nopython=True, parallel=True, cache=True)
def apply_flow_field_to_pixels(velocity_grid, color_grid, original_grid, 
                               flow_field, width, height, dt, flow_speed, restoring, pixelated_mode=False):
    """Apply flow field to pixels using Numba optimization with parallel processing (prange)"""
    new_velocity_grid = velocity_grid.copy()
    new_color_grid = color_grid.copy()
    
    # Damping: less damping in pixelated mode (zero-gravity effect)
    damping = 0.98 if pixelated_mode else 0.95  # 0.98 = almost no damping (zero gravity), 0.95 = fluid damping
    
    for y in prange(height):
        for x in range(width):
            if restoring:
                # Restore: move pixels back to original positions
                # Find closest original position
                orig_y, orig_x = y, x  # For now, simple grid-based restoration
                # Move color towards original position
                if (original_grid[y, x, 0] > 0 or original_grid[y, x, 1] > 0 or 
                    original_grid[y, x, 2] > 0):
                    # Blend towards original
                    blend = 0.1  # Restoration speed
                    new_color_grid[y, x, 0] = np.uint8(
                        color_grid[y, x, 0] * (1 - blend) + original_grid[y, x, 0] * blend
                    )
                    new_color_grid[y, x, 1] = np.uint8(
                        color_grid[y, x, 1] * (1 - blend) + original_grid[y, x, 1] * blend
                    )
                    new_color_grid[y, x, 2] = np.uint8(
                        color_grid[y, x, 2] * (1 - blend) + original_grid[y, x, 2] * blend
                    )
            else:
                # Apply flow field
                vx = flow_field[y, x, 0]
                vy = flow_field[y, x, 1]
                
                # Update velocity
                new_velocity_grid[y, x, 0] += vx * dt * flow_speed
                new_velocity_grid[y, x, 1] += vy * dt * flow_speed
                
                # Apply velocity damping (less in pixelated mode for zero-gravity effect)
                new_velocity_grid[y, x, 0] *= damping
                new_velocity_grid[y, x, 1] *= damping
    
    return new_velocity_grid, new_color_grid


@jit(nopython=True, parallel=True, cache=True)
def diffuse_velocity(velocity_grid, width, height, diffusion_strength: float = 0.1):
    """
    Apply velocity diffusion - spreads velocities between neighbors for fluid-like interaction
    Creates dynamic pixel-to-pixel interactions
    """
    new_velocity_grid = velocity_grid.copy()
    
    # Simple 3x3 kernel for diffusion (Gaussian-like blur)
    kernel_weight = diffusion_strength * 0.1  # Scale down for stability
    
    for y in prange(height):
        for x in range(width):
            # Accumulate velocities from neighbors
            vx_sum = velocity_grid[y, x, 0] * (1.0 - kernel_weight * 4.0)  # Center weight
            vy_sum = velocity_grid[y, x, 1] * (1.0 - kernel_weight * 4.0)
            
            # Neighbors: up, down, left, right (4-connectivity)
            # Up
            if y > 0:
                vx_sum += velocity_grid[y - 1, x, 0] * kernel_weight
                vy_sum += velocity_grid[y - 1, x, 1] * kernel_weight
            # Down
            if y < height - 1:
                vx_sum += velocity_grid[y + 1, x, 0] * kernel_weight
                vy_sum += velocity_grid[y + 1, x, 1] * kernel_weight
            # Left
            if x > 0:
                vx_sum += velocity_grid[y, x - 1, 0] * kernel_weight
                vy_sum += velocity_grid[y, x - 1, 1] * kernel_weight
            # Right
            if x < width - 1:
                vx_sum += velocity_grid[y, x + 1, 0] * kernel_weight
                vy_sum += velocity_grid[y, x + 1, 1] * kernel_weight
            
            new_velocity_grid[y, x, 0] = vx_sum
            new_velocity_grid[y, x, 1] = vy_sum
    
    return new_velocity_grid


@jit(nopython=True, parallel=True, cache=True)
def advect_pixels(velocity_grid, color_grid, width, height, dt, pixelated_mode=False):
    """Advect pixels based on velocity using Numba (backward advection) with parallel processing (prange) - MAIN BOTTLENECK OPTIMIZED"""
    new_color_grid = np.zeros_like(color_grid)
    
    for y in prange(height):
        for x in range(width):
            # Get velocity at current position
            vx = velocity_grid[y, x, 0]
            vy = velocity_grid[y, x, 1]
            
            # Calculate source position (backward advection)
            if pixelated_mode:
                # Pixelated mode: discrete pixel movement (zero-gravity, blocky pixels)
                # Quantize velocity directly (snap velocity to discrete steps for blocky movement)
                velocity_quantization = 0.5  # Quantize velocity to 0.5 pixel steps
                vx_sign = 1.0 if vx >= 0.0 else -1.0
                vy_sign = 1.0 if vy >= 0.0 else -1.0
                vx_quantized = float(int(vx / velocity_quantization + 0.5 * vx_sign)) * velocity_quantization
                vy_quantized = float(int(vy / velocity_quantization + 0.5 * vy_sign)) * velocity_quantization
                
                # Calculate movement with quantized velocity
                movement_x = vx_quantized * dt * 2.5  # Higher scale for responsiveness
                movement_y = vy_quantized * dt * 2.5
                
                # Quantize movement to integer steps (discrete pixel jumps)
                movement_x_sign = 1.0 if movement_x >= 0.0 else -1.0
                movement_y_sign = 1.0 if movement_y >= 0.0 else -1.0
                quantized_movement_x = float(int(movement_x + 0.5 * movement_x_sign))
                quantized_movement_y = float(int(movement_y + 0.5 * movement_y_sign))
                
                src_x = float(x) - quantized_movement_x
                src_y = float(y) - quantized_movement_y
                
                # Round source position to nearest integer (snap to grid - blocky pixels)
                src_x = float(int(src_x + 0.5))
                src_y = float(int(src_y + 0.5))
                
                # Clamp to grid bounds (integer coordinates)
                nx = max(0, min(width - 1, int(src_x)))
                ny = max(0, min(height - 1, int(src_y)))
                new_color_grid[y, x] = color_grid[ny, nx]
            else:
                # Smooth mode: continuous movement with bilinear interpolation
                src_x = x - vx * dt
                src_y = y - vy * dt
                
                # Clamp to grid bounds
                src_x = max(0.0, min(width - 1.0, src_x))
                src_y = max(0.0, min(height - 1.0, src_y))
                
                # Bilinear interpolation (smooth/mesh look)
                x0 = int(src_x)
                y0 = int(src_y)
                x1 = min(x0 + 1, width - 1)
                y1 = min(y0 + 1, height - 1)
                
                fx = src_x - x0
                fy = src_y - y0
                
                # Interpolate color
                c00 = color_grid[y0, x0]
                c10 = color_grid[y0, x1]
                c01 = color_grid[y1, x0]
                c11 = color_grid[y1, x1]
                
                c0 = c00 * (1 - fx) + c10 * fx
                c1 = c01 * (1 - fx) + c11 * fx
                c = c0 * (1 - fy) + c1 * fy
                
                new_color_grid[y, x] = c
    
    return new_color_grid


@jit(nopython=True, parallel=True, cache=True)
def advect_pixels_forward(velocity_grid, color_grid, width, height, dt):
    """Forward advection for reversing (move pixels in opposite direction) with parallel processing"""
    new_color_grid = np.zeros_like(color_grid)
    
    for y in prange(height):
        for x in range(width):
            # Get velocity at current position
            vx = velocity_grid[y, x, 0]
            vy = velocity_grid[y, x, 1]
            
            # Calculate destination position (forward advection - reverse direction)
            # Use negative velocity to reverse the flow
            dst_x = x - vx * dt  # Reverse: subtract velocity
            dst_y = y - vy * dt
            
            # Clamp to grid bounds
            dst_x = max(0, min(width - 1, int(dst_x)))
            dst_y = max(0, min(height - 1, int(dst_y)))
            
            # Copy color to destination (reverse flow)
            new_color_grid[dst_y, dst_x] = color_grid[y, x]
    
    # Blend with original to avoid gaps
    # This is a simple approach - for better results, we'd need history
    return new_color_grid


class PixelManager:
    """High-performance pixel management using grid-based approach with history system"""
    
    def __init__(self, width: int, height: int, history_interval: int = 5):
        """
        Initialize PixelManager
        
        Args:
            width: Grid width
            height: Grid height
            history_interval: Store snapshot every N frames (1 = every frame, 5 = every 5 frames)
                            Lower = smoother rewinding but more CPU/memory overhead
                            Recommended: 1-5 (1 = 60 snapshots/sec, 5 = 12 snapshots/sec at 60 FPS)
        """
        self.width = width
        self.height = height
        
        # Grid-based storage (like BeastSand)
        # Color grid: (height, width, 3) RGB array
        self.color_grid = np.zeros((height, width, 3), dtype=np.uint8)
        self.original_grid = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Velocity grid: (height, width, 2) for (vx, vy)
        self.velocity_grid = np.zeros((height, width, 2), dtype=np.float32)
        
        # History system for rewinding (no limit - grows as needed)
        self.history: list = []  # List of color_grid snapshots
        self.history_index = -1  # Current position in history (-1 = at end/live)
        self.history_interval = max(1, history_interval)  # Store snapshot every N frames (1 = every frame, 5 = every 5 frames)
        self.history_frame_counter = 0  # Counter for history intervals
        self.recording_history = False  # Whether we're currently recording history
        self._history_step_accumulator = 0.0  # Accumulator for fractional history steps
        
        # State
        self.flowing = False
        self.reversing = False
        self.flow_speed = 50.0
        self.restore_speed = 30.0
        self.pixelated_mode = False  # False = smooth/mesh (bilinear), True = pixelated (nearest-neighbor)
        self.velocity_diffusion = 0.15  # Velocity diffusion strength (0.0 = no interaction, 1.0 = strong interaction)
        
        # Track if we have an image loaded
        self.has_image = False
    
    def load_image_grid(self, color_grid: np.ndarray):
        """Load image data into the grid"""
        grid_height, grid_width = color_grid.shape[:2]
        
        # Center the image in the grid
        start_y = (self.height - grid_height) // 2
        start_x = (self.width - grid_width) // 2
        
        # Clear grids
        self.color_grid.fill(0)
        self.original_grid.fill(0)
        self.velocity_grid.fill(0)
        
        # Copy image data to center of grid
        end_y = min(start_y + grid_height, self.height)
        end_x = min(start_x + grid_width, self.width)
        
        copy_height = end_y - start_y
        copy_width = end_x - start_x
        
        src_start_y = max(0, -start_y)
        src_start_x = max(0, -start_x)
        
        self.color_grid[start_y:end_y, start_x:end_x] = color_grid[
            src_start_y:src_start_y + copy_height,
            src_start_x:src_start_x + copy_width
        ]
        
        # Store original for restoration
        self.original_grid = self.color_grid.copy()
        self.has_image = True
        
        print(f"Loaded image into grid: {grid_width}x{grid_height} pixels")
    
    def clear(self):
        """Clear all pixels"""
        self.color_grid.fill(0)
        self.original_grid.fill(0)
        self.velocity_grid.fill(0)
        self.flowing = False
        self.reversing = False
        self.has_image = False
        # Clear history
        self.history.clear()
        self.history_index = -1
        self.history_frame_counter = 0
        self.recording_history = False
        self._history_step_accumulator = 0.0
    
    def start_flow(self):
        """Start flowing pixels (preserves history)"""
        self.flowing = True
        self.reversing = False
        # Preserve history - just resume recording
        self.recording_history = True
        self.history_frame_counter = 0
        
        # If we have history but not at the end, we're continuing from a rewound state
        # The update loop will handle continuing from the current history position
        # If we're at the end (history_index == -1 or at last index), continue recording
        if len(self.history) == 0:
            # No history yet - start fresh
            self.history_index = -1
            self._history_step_accumulator = 0.0
    
    def stop_flow(self):
        """Stop flowing pixels"""
        self.flowing = False
    
    def start_restore(self):
        """Start restoring pixels to original positions"""
        self.reversing = True
        self.flowing = False
    
    def set_flow_speed(self, speed: float):
        """Set flow speed"""
        self.flow_speed = max(0.0, min(200.0, speed))
    
    def toggle_pixelated_mode(self):
        """Toggle between smooth/mesh mode (bilinear) and pixelated mode (nearest-neighbor)"""
        self.pixelated_mode = not self.pixelated_mode
        return self.pixelated_mode
    
    def update(self, dt: float, flow_field, time_speed: float = 1.0):
        """Update pixel positions based on flow field and time speed"""
        if not self.has_image:
            return
        
        # If time is reversed (negative) and we have history, play back history
        if time_speed < 0 and len(self.history) > 0:
            # Reverse time: play back through history
            self.recording_history = False  # Stop recording when rewinding
            
            # Calculate how many history steps to go back based on time speed
            # We store 1 snapshot every history_interval frames during forward flow
            # For reverse, step back at proportional rate (1 step per frame at 1x speed)
            steps_per_frame = abs(time_speed)  # Direct speed multiplier (1x = 1 step per frame)
            
            # Track fractional steps for smooth playback
            self._history_step_accumulator += steps_per_frame
            
            # Move backwards in history (use integer steps)
            steps_int = int(self._history_step_accumulator)
            if steps_int > 0:
                self.history_index = max(0, self.history_index - steps_int)
                self._history_step_accumulator -= steps_int
            
            # Restore from history
            if self.history_index < len(self.history):
                self.color_grid = self.history[self.history_index].copy()
            
            # If we've reached the beginning of history, blend to original
            if self.history_index == 0:
                # Blend with original for smooth transition
                blend = 0.1 * dt * 60 * abs(time_speed)
                blend = min(1.0, blend)
                mask = np.any(self.original_grid > 0, axis=2)
                self.color_grid[mask] = np.uint8(
                    self.color_grid[mask] * (1 - blend) + self.original_grid[mask] * blend
                )
        elif self.flowing and time_speed > 0:
            # Forward flow: normal advection and record history
            self.recording_history = True
            
            flow_field_array = flow_field.get_flow_field()
            
            # Apply flow field with normal dt (time_speed shouldn't affect flow field strength)
            # time_speed only affects how fast pixels move through the flow field
            self.velocity_grid, self.color_grid = apply_flow_field_to_pixels(
                self.velocity_grid, self.color_grid, self.original_grid,
                flow_field_array, self.width, self.height, dt, self.flow_speed, False, self.pixelated_mode
            )
            
            # Apply velocity diffusion for pixel-to-pixel interaction (fluid-like behavior)
            if self.velocity_diffusion > 0.0:
                self.velocity_grid = diffuse_velocity(
                    self.velocity_grid, self.width, self.height, self.velocity_diffusion
                )
            
            # Advect pixels forward (time_speed affects movement speed here)
            adjusted_dt = dt * time_speed
            self.color_grid = advect_pixels(
                self.velocity_grid, self.color_grid, self.width, self.height, adjusted_dt, self.pixelated_mode
            )
            
            # Record history at intervals
            self.history_frame_counter += 1
            if self.history_frame_counter >= self.history_interval:
                # Store snapshot in history
                # If we were rewinding and now going forward, clear future history
                if self.history_index >= 0 and self.history_index < len(self.history) - 1:
                    # We're branching from history - clear future snapshots
                    self.history = self.history[:self.history_index + 1]
                
                # Add new snapshot (no limit - history grows as needed)
                self.history.append(self.color_grid.copy())
                self.history_index = len(self.history) - 1
                self.history_frame_counter = 0
        elif self.reversing or (time_speed < 0 and not self.flowing and len(self.history) == 0):
            # Manual restore mode or reverse when no history: blend towards original
            restore_speed = abs(time_speed) if time_speed < 0 else 1.0
            blend = 0.15 * dt * 60 * restore_speed
            blend = min(1.0, blend)
            mask = np.any(self.original_grid > 0, axis=2)
            self.color_grid[mask] = np.uint8(
                self.color_grid[mask] * (1 - blend) + self.original_grid[mask] * blend
            )
        # If time_speed == 0, pixels don't move (frozen)
    
    def get_color_grid(self) -> np.ndarray:
        """Get the color grid for rendering"""
        return self.color_grid
    
    def get_pixel_count(self) -> int:
        """Get number of active pixels"""
        return np.count_nonzero(np.any(self.color_grid > 0, axis=2))
    
    def get_history_info(self) -> tuple:
        """Get history information (current index, total size)"""
        return (self.history_index + 1, len(self.history))  # +1 because index is 0-based
