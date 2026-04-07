"""Flowing Pixels - High-Performance Image Warping with Flow Fields (BeastSand Foundation)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pygame
import numpy as np
import psutil
from typing import Optional

from image_loader import load_image_as_grid, select_image_file
from flow_fields import FlowFieldGenerator, FlowPattern
from pixel_manager import PixelManager
from slider import Slider
from preset_selector import PresetSelector

# Settings - Optimized for Intel Core Ultra 7 265KF (20 cores, 5.2-5.5 GHz) + RTX 5070 Ti
# CPU: Intel Core Ultra 7 265KF (20 cores, 20 threads) - Excellent for NumPy/Numba parallel processing
# GPU: RTX 5070 Ti (16GB VRAM) - Monitor: 3440x1440@180Hz - Lots of VRAM headroom!
# RAM: 64GB - Plenty of headroom for larger grids
#
# PERFORMANCE TEST RESULTS:
# - ✅ 60 FPS stable with GRID_WIDTH=640, GRID_HEIGHT=360, HISTORY_INTERVAL=1
# - ✅ Parallel processing enabled on all computation-heavy functions (8 functions total)
# - ✅ 60 snapshots/sec for smooth time rewinding

GRID_WIDTH = 640  # Internal grid resolution (CURRENT PRODUCTION SETTING - ✅ Tested: 60 FPS)
GRID_HEIGHT = 360  # Current production setting (matches 16:9 aspect ratio - ✅ Tested: 60 FPS)
DISPLAY_WIDTH = 1920  # Display resolution (can use 3440x1440 for native with 16GB VRAM!)
DISPLAY_HEIGHT = 1080
FPS = 60  # Target FPS

# History settings (affects rewinding smoothness vs performance)
# TESTED & VERIFIED: HISTORY_INTERVAL = 1 achieves stable 60 FPS with parallel processing enabled
HISTORY_INTERVAL = 1  # Store snapshot every N frames (60 snapshots/sec at 60 FPS - CURRENT PRODUCTION SETTING)
                      # Lower = smoother rewinding but more CPU/memory overhead
                      # 1 = 60 snapshots/sec (smoothest, frame-perfect rewinding) - CURRENT SETTING (✅ Tested: 60 FPS)
                      # 2 = 30 snapshots/sec (balanced, but more overhead)
                      # 5 = 12 snapshots/sec (original working setting - less overhead)

# Colors
BG_COLOR = (10, 10, 20)

pygame.init()


class FlowingPixelsApp:
    """High-performance Flowing Pixels application using grid-based approach"""
    
    def __init__(self, display_width: int = DISPLAY_WIDTH, display_height: int = DISPLAY_HEIGHT,
                 grid_width: int = GRID_WIDTH, grid_height: int = GRID_HEIGHT):
        self.display_width = display_width
        self.display_height = display_height
        self.grid_width = grid_width
        self.grid_height = grid_height
        
        # Setup pygame (resizable window)
        self.screen = pygame.display.set_mode((display_width, display_height), pygame.RESIZABLE)
        pygame.display.set_caption("Flowing Pixels - High-Performance Flow Fields")
        self.clock = pygame.time.Clock()
        self.running = True
        self.fullscreen = False
        
        # Flow field generator
        self.flow_field = FlowFieldGenerator(grid_width, grid_height)
        self.flow_field.set_pattern(FlowPattern.PERLIN)
        self.flow_field.set_strength(1.0)
        self.flow_field.set_time_speed(1.0)  # Initialize time speed
        
        # Pixel manager (grid-based)
        self.pixel_manager = PixelManager(grid_width, grid_height, history_interval=HISTORY_INTERVAL)
        
        # State
        self.show_flow_field = False
        self.mouse_dragging = False
        self.mouse_button_down = False  # Track if mouse button is held down
        self.mouse_radius = 80.0  # Radius of mouse flow influence
        self.last_mouse_x = None  # Last mouse position for calculating delta
        self.last_mouse_y = None
        self.current_mouse_x_grid = None  # Current mouse position in grid coordinates
        self.current_mouse_y_grid = None
        self.disturbance_radius = 100.0
        self.disturbance_strength = 10.0
        self.time_speed = 1.0  # Time speed (0.0 = stopped, 1.0 = normal, 10.0 = 10x, negative = reverse)
        self.last_image_path = None  # Store path of last loaded image for auto-refresh
        
        # Performance monitoring
        self.frame_count = 0
        self.fps_timer = 0.0
        self.current_fps = 0.0
        self.memory_usage = 0.0
        self.log_interval = 2.0  # Log every 2 seconds
        self.log_timer = 0.0
        
        # Fonts
        self.font_large = pygame.font.Font(None, 36)
        self.font_medium = pygame.font.Font(None, 24)
        self.font_small = pygame.font.Font(None, 18)
        
        # Reusable surfaces (avoid creating every frame)
        self.grid_surface = pygame.Surface((grid_width, grid_height))
        
        # Sliders for settings (positions will be updated on resize)
        self.slider_width = 200
        self.slider_height = 20
        self.slider_start_y = 100
        
        self.slider_flow_speed = Slider(
            0, self.slider_start_y, self.slider_width, self.slider_height,
            0.0, 200.0, self.pixel_manager.flow_speed, "Flow Speed"
        )
        self.slider_flow_strength = Slider(
            0, self.slider_start_y + 50, self.slider_width, self.slider_height,
            0.0, 5.0, self.flow_field.strength, "Flow Strength"
        )
        self.slider_time_speed = Slider(
            0, self.slider_start_y + 100, self.slider_width, self.slider_height,
            -10.0, 10.0, self.time_speed, "Time Speed"
        )
        
        # Ratio presets (11 presets, 16:9 aspect ratio, middle = default 640x360)
        self.ratio_presets = [
            ("256×144", (256, 144)),      # 16:9, very low quality (fast)
            ("320×180", (320, 180)),      # 16:9, low quality
            ("426×240", (426, 240)),      # 16:9, low-medium quality
            ("512×288", (512, 288)),      # 16:9, medium-low quality
            ("640×360", (640, 360)),      # 16:9, medium quality (DEFAULT)
            ("768×432", (768, 432)),      # 16:9, medium-high quality
            ("852×480", (852, 480)),      # 16:9, high-medium quality
            ("1024×576", (1024, 576)),    # 16:9, high quality
            ("1280×720", (1280, 720)),    # 16:9, very high quality (720p)
            ("1536×864", (1536, 864)),    # 16:9, ultra high quality
            ("1920×1080", (1920, 1080))   # 16:9, maximum quality (1080p)
        ]
        # Vertical layout: buttons stack up and down
        self.preset_button_width = 30  # Square buttons
        self.preset_button_height = 30
        
        self.ratio_preset_selector = PresetSelector(
            0, self.slider_start_y + 160, self.preset_button_width, self.preset_button_height,
            self.ratio_presets, default_index=4, label="Ratio", vertical=True  # 640x360 is default (index 4)
        )
        
        # Initialize UI positions
        self._update_ui_positions()
        
        print("Flowing Pixels (High-Performance) - Ready!")
        print("Press 'I' to import an image")
        print(f"Grid resolution: {grid_width}x{grid_height}")
        print(f"Display resolution: {display_width}x{display_height}")
    
    def load_image(self, image_path: Optional[str] = None):
        """Load an image and convert to grid"""
        if image_path is None:
            image_path = select_image_file()
        
        if not image_path:
            print("No image selected")
            return
        
        # Clear old image before loading new one
        if self.pixel_manager.has_image:
            self.pixel_manager.clear()
            print("Cleared previous image")
        
        # Load image as grid
        result = load_image_as_grid(image_path, self.grid_width, self.grid_height)
        if result is None:
            print("Failed to load image")
            return
        
        color_grid, orig_width, orig_height = result
        self.pixel_manager.load_image_grid(color_grid)
        self.last_image_path = image_path  # Store path for auto-refresh
        print(f"Image loaded: {orig_width}x{orig_height} -> {self.grid_width}x{self.grid_height} grid")
    
    def handle_events(self):
        """Handle pygame events"""
        mouse_x, mouse_y = pygame.mouse.get_pos()
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            
            elif event.type == pygame.VIDEORESIZE:
                # Handle window resize
                if not self.fullscreen:
                    self.display_width = event.w
                    self.display_height = event.h
                    self.screen = pygame.display.set_mode((self.display_width, self.display_height), pygame.RESIZABLE)
                    print(f"Window resized: {self.display_width}x{self.display_height}")
                    self._update_ui_positions()
            
            elif event.type == pygame.KEYDOWN:
                self.handle_keydown(event.key)
            
            # Handle slider/preset events first (they capture mouse input)
            slider_handled = False
            if event.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP, pygame.MOUSEMOTION):
                if self.ratio_preset_selector.handle_event(event):
                    slider_handled = True
                    # Get new grid dimensions
                    new_width, new_height = self.ratio_preset_selector.get_preset_value()
                    if new_width != self.grid_width or new_height != self.grid_height:
                        self.resize_grid(new_width, new_height)
                elif self.slider_flow_speed.handle_event(event):
                    slider_handled = True
                    self.pixel_manager.set_flow_speed(self.slider_flow_speed.value)
                elif self.slider_flow_strength.handle_event(event):
                    slider_handled = True
                    self.flow_field.set_strength(self.slider_flow_strength.value)
                elif self.slider_time_speed.handle_event(event):
                    slider_handled = True
                    self.time_speed = self.slider_time_speed.value
                    self.flow_field.set_time_speed(self.time_speed)
            
            # Update slider hover states
            self.slider_flow_speed.update_hover(mouse_x, mouse_y)
            self.slider_flow_strength.update_hover(mouse_x, mouse_y)
            self.slider_time_speed.update_hover(mouse_x, mouse_y)
            
            # Only handle other mouse events if sliders didn't handle it
            if not slider_handled:
                if event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button == 1 or event.button == 3:  # Left or right click
                        self.mouse_button_down = True
                        self.mouse_dragging = True
                        # Initialize mouse position
                        screen_mouse_x, screen_mouse_y = event.pos
                        self.last_mouse_x = screen_mouse_x
                        self.last_mouse_y = screen_mouse_y
                        # Convert to grid coordinates
                        scale_x = self.grid_width / self.display_width
                        scale_y = self.grid_height / self.display_height
                        self.current_mouse_x_grid = screen_mouse_x * scale_x
                        self.current_mouse_y_grid = screen_mouse_y * scale_y
                    elif event.button == 4:  # Scroll up
                        self.pixel_manager.set_flow_speed(self.pixel_manager.flow_speed + 10.0)
                        self.slider_flow_speed.value = self.pixel_manager.flow_speed
                        print(f"Flow speed: {self.pixel_manager.flow_speed:.1f}")
                    elif event.button == 5:  # Scroll down
                        self.pixel_manager.set_flow_speed(max(0.0, self.pixel_manager.flow_speed - 10.0))
                        self.slider_flow_speed.value = self.pixel_manager.flow_speed
                        print(f"Flow speed: {self.pixel_manager.flow_speed:.1f}")
                
                elif event.type == pygame.MOUSEBUTTONUP:
                    if event.button == 1 or event.button == 3:  # Left or right click release
                        self.mouse_button_down = False
                        self.mouse_dragging = False
                        self.last_mouse_x = None
                        self.last_mouse_y = None
                        self.current_mouse_x_grid = None
                        self.current_mouse_y_grid = None
                
                elif event.type == pygame.MOUSEWHEEL:
                    speed_change = event.y * 5.0
                    new_speed = self.pixel_manager.flow_speed + speed_change
                    self.pixel_manager.set_flow_speed(max(0.0, min(200.0, new_speed)))
                    self.slider_flow_speed.value = self.pixel_manager.flow_speed
    
    def handle_keydown(self, key):
        """Handle key presses"""
        if key == pygame.K_ESCAPE:
            self.running = False
        elif key == pygame.K_SPACE:
            # Toggle flow
            if self.pixel_manager.flowing:
                self.pixel_manager.stop_flow()
                # Reset time speed to stop rewinding
                self.time_speed = 0.0
                self.flow_field.set_time_speed(self.time_speed)
                self.slider_time_speed.value = self.time_speed
                print("Flow stopped")
            else:
                self.pixel_manager.start_flow()
                # Reset time speed to forward
                if self.time_speed <= 0:
                    self.time_speed = 1.0
                    self.flow_field.set_time_speed(self.time_speed)
                    self.slider_time_speed.value = self.time_speed
                print("Flow started")
        elif key == pygame.K_r:
            # Toggle reverse time (forward/back)
            if self.time_speed > 0:
                self.time_speed = -self.time_speed
            elif self.time_speed < 0:
                self.time_speed = abs(self.time_speed)
            else:
                self.time_speed = -1.0  # Start reverse if stopped
            self.flow_field.set_time_speed(self.time_speed)
            self.slider_time_speed.value = self.time_speed
            direction = "REVERSE" if self.time_speed < 0 else "FORWARD"
            print(f"Time direction: {direction}, Speed: {abs(self.time_speed):.2f}x")
        elif key == pygame.K_i:
            # Import image
            self.load_image()
        elif key == pygame.K_1:
            self.flow_field.set_pattern(FlowPattern.PERLIN)
            print("Flow pattern: Perlin Noise")
        elif key == pygame.K_2:
            self.flow_field.set_pattern(FlowPattern.SPIRAL)
            print("Flow pattern: Spiral")
        elif key == pygame.K_3:
            self.flow_field.set_pattern(FlowPattern.ZERO_GRAVITY)
            print("Flow pattern: Zero Gravity (mouse-based)")
        elif key == pygame.K_4:
            self.flow_field.set_pattern(FlowPattern.GRAVITY_WELL)
            print("Flow pattern: Gravity Well")
        elif key == pygame.K_5:
            self.flow_field.set_pattern(FlowPattern.WIND)
            print("Flow pattern: Wind")
        elif key == pygame.K_6:
            self.flow_field.set_pattern(FlowPattern.EXPLOSION)
            print("Flow pattern: Explosion")
        elif key == pygame.K_7:
            self.flow_field.set_pattern(FlowPattern.BLACK_HOLE)
            print("Flow pattern: Black Hole")
        elif key == pygame.K_8:
            self.flow_field.set_pattern(FlowPattern.VORTEX)
            print("Flow pattern: Vortex")
        elif key == pygame.K_9:
            self.flow_field.set_pattern(FlowPattern.SHOCK_WAVE)
            print("Flow pattern: Shock Wave")
        elif key == pygame.K_f:
            # Toggle flow field visualization
            self.show_flow_field = not self.show_flow_field
            print(f"Flow field visualization: {'ON' if self.show_flow_field else 'OFF'}")
        elif key == pygame.K_c:
            # Clear pixels
            self.pixel_manager.clear()
            print("Pixels cleared")
        elif key == pygame.K_PLUS or key == pygame.K_EQUALS:
            new_strength = self.flow_field.strength + 0.1
            self.flow_field.set_strength(new_strength)
            self.slider_flow_strength.value = self.flow_field.strength
            print(f"Flow strength: {self.flow_field.strength:.2f}")
        elif key == pygame.K_MINUS:
            new_strength = self.flow_field.strength - 0.1
            self.flow_field.set_strength(new_strength)
            self.slider_flow_strength.value = self.flow_field.strength
            print(f"Flow strength: {self.flow_field.strength:.2f}")
        elif key == pygame.K_LEFTBRACKET:  # [ - Slow down time
            new_speed = self.time_speed - 0.25
            self.time_speed = max(-10.0, min(10.0, new_speed))
            self.flow_field.set_time_speed(self.time_speed)
            self.slider_time_speed.value = self.time_speed
            print(f"Time speed: {self.time_speed:.2f}x")
        elif key == pygame.K_RIGHTBRACKET:  # ] - Speed up time
            new_speed = self.time_speed + 0.25
            self.time_speed = max(-10.0, min(10.0, new_speed))
            self.flow_field.set_time_speed(self.time_speed)
            self.slider_time_speed.value = self.time_speed
            print(f"Time speed: {self.time_speed:.2f}x")
        elif key == pygame.K_0:  # 0 - Stop time
            self.time_speed = 0.0
            self.flow_field.set_time_speed(self.time_speed)
            self.slider_time_speed.value = self.time_speed
            print("Time speed: 0.0x (STOPPED)")
        elif key == pygame.K_F11:  # F11 - Toggle fullscreen
            self.toggle_fullscreen()
        elif key == pygame.K_p:  # P - Toggle pixelated mode
            pixelated = self.pixel_manager.toggle_pixelated_mode()
            mode_name = "PIXELATED" if pixelated else "SMOOTH"
            print(f"Mode: {mode_name}")
    
    def resize_grid(self, new_width: int, new_height: int):
        """Resize the grid to new dimensions"""
        print(f"Resizing grid: {self.grid_width}x{self.grid_height} -> {new_width}x{new_height}")
        
        # Store current settings
        had_image = self.pixel_manager.has_image
        current_pattern = self.flow_field.pattern
        current_pixelated_mode = self.pixel_manager.pixelated_mode
        stored_image_path = self.last_image_path  # Store image path for auto-refresh
        
        # Update grid dimensions
        self.grid_width = new_width
        self.grid_height = new_height
        
        # Recreate grid surface
        self.grid_surface = pygame.Surface((new_width, new_height))
        
        # Recreate flow field generator (preserve pattern)
        self.flow_field = FlowFieldGenerator(new_width, new_height)
        self.flow_field.set_pattern(current_pattern)
        self.flow_field.set_strength(self.slider_flow_strength.value)
        self.flow_field.set_time_speed(self.time_speed)
        
        # Recreate pixel manager (preserve settings)
        self.pixel_manager = PixelManager(new_width, new_height, history_interval=HISTORY_INTERVAL)
        self.pixel_manager.set_flow_speed(self.slider_flow_speed.value)
        self.pixel_manager.pixelated_mode = current_pixelated_mode
        
        # Auto-refresh image if we had one loaded
        if had_image and stored_image_path:
            result = load_image_as_grid(stored_image_path, new_width, new_height)
            if result is not None:
                color_grid, orig_width, orig_height = result
                self.pixel_manager.load_image_grid(color_grid)
                print(f"Image auto-refreshed: {orig_width}x{orig_height} -> {new_width}x{new_height} grid")
            else:
                print("Failed to auto-refresh image")
        
        print(f"Grid resized to {new_width}x{new_height}")
    
    def _update_ui_positions(self):
        """Update UI element positions based on current display size"""
        slider_x = self.display_width - self.slider_width - 20
        preset_x = slider_x + self.slider_width - self.preset_button_width  # Right-aligned with slider
        
        # Update slider positions
        self.slider_flow_speed.x = slider_x
        self.slider_flow_speed.y = self.slider_start_y
        self.slider_flow_strength.x = slider_x
        self.slider_flow_strength.y = self.slider_start_y + 50
        self.slider_time_speed.x = slider_x
        self.slider_time_speed.y = self.slider_start_y + 100
        
        # Update preset selector position
        self.ratio_preset_selector.x = preset_x
        self.ratio_preset_selector.y = self.slider_start_y + 160
    
    def toggle_fullscreen(self):
        """Toggle between fullscreen and windowed mode"""
        self.fullscreen = not self.fullscreen
        if self.fullscreen:
            # Go fullscreen at native resolution
            self.screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
            self.display_width = self.screen.get_width()
            self.display_height = self.screen.get_height()
            print(f"Fullscreen: {self.display_width}x{self.display_height}")
        else:
            # Return to windowed mode
            self.display_width = DISPLAY_WIDTH
            self.display_height = DISPLAY_HEIGHT
            self.screen = pygame.display.set_mode((self.display_width, self.display_height), pygame.RESIZABLE)
            print(f"Windowed: {self.display_width}x{self.display_height}")
        
        # Update UI element positions after resize
        self._update_ui_positions()
    
    def update(self, dt: float):
        """Update simulation"""
        # Only update if we have an image
        if not self.pixel_manager.has_image:
            return  # Skip updates if no image loaded
        
        # Only update flow field if we're actually flowing or time is moving
        needs_flow_update = (self.pixel_manager.flowing or self.time_speed != 0.0 or 
                           (self.flow_field.pattern == FlowPattern.ZERO_GRAVITY and self.mouse_button_down))
        
        if needs_flow_update:
            # Handle mouse-based flow for zero gravity pattern
            if self.flow_field.pattern == FlowPattern.ZERO_GRAVITY:
                if self.mouse_button_down:
                    mouse_x, mouse_y = pygame.mouse.get_pos()
                    # Convert screen coordinates to grid coordinates
                    scale_x = self.grid_width / self.display_width
                    scale_y = self.grid_height / self.display_height
                    mouse_x_grid = mouse_x * scale_x
                    mouse_y_grid = mouse_y * scale_y
                    
                    # Update current mouse position
                    self.current_mouse_x_grid = mouse_x_grid
                    self.current_mouse_y_grid = mouse_y_grid
                    
                    # Calculate mouse movement delta (for drag direction)
                    if self.last_mouse_x is not None and self.last_mouse_y is not None:
                        mouse_dx = (mouse_x - self.last_mouse_x) * scale_x
                        mouse_dy = (mouse_y - self.last_mouse_y) * scale_y
                    else:
                        mouse_dx = 0.0
                        mouse_dy = 0.0
                    
                    # Use flow strength for mouse drag strength (multiply by base strength)
                    base_strength = 100.0  # Base strength multiplier
                    mouse_strength = self.flow_field.strength * base_strength
                    
                    # Apply mouse flow field (will zero field first, then apply mouse flow)
                    # Pass 0,0 for mouse_dx/dy if not moving to create circular flow
                    self.flow_field.apply_mouse_flow(
                        mouse_x_grid, mouse_y_grid, 
                        mouse_dx, mouse_dy, 
                        self.mouse_radius, mouse_strength
                    )
                    
                    self.last_mouse_x = mouse_x
                    self.last_mouse_y = mouse_y
                else:
                    # Mouse not held down - zero out flow field (zero gravity)
                    self.flow_field.update(dt)  # This will generate zero flow field
            else:
                # Update flow field normally (always updates forward for animation, even if time is reversed)
                self.flow_field.update(dt)
        
        # Update pixels with time speed (this controls actual pixel movement)
        # Only update if flowing or time is moving
        if self.pixel_manager.flowing or self.time_speed != 0.0:
            self.pixel_manager.update(dt, self.flow_field, self.time_speed)
        
        # Performance monitoring
        self.frame_count += 1
        self.fps_timer += dt
        self.log_timer += dt
        
        if self.fps_timer >= 1.0:
            self.current_fps = self.frame_count / self.fps_timer
            self.memory_usage = psutil.Process().memory_info().rss / 1024 / 1024  # MB
            self.frame_count = 0
            self.fps_timer = 0.0
        
        # Log performance metrics periodically
        if self.log_timer >= self.log_interval:
            self._log_performance()
            self.log_timer = 0.0
    
    def _log_performance(self):
        """Log performance metrics to console"""
        # Get pixel manager info
        pixel_count = self.pixel_manager.get_pixel_count()
        history_index, history_size = self.pixel_manager.get_history_info()
        
        # Get flow state
        flow_state = "FLOWING" if self.pixel_manager.flowing else ("REWINDING" if self.time_speed < 0 else "IDLE")
        
        # Calculate history memory (approximate)
        history_mb = (history_size * self.grid_width * self.grid_height * 3) / (1024 * 1024) if history_size > 0 else 0
        
        # Log to console
        print(f"[PERF] FPS: {self.current_fps:.1f} | "
              f"Memory: {self.memory_usage:.1f} MB | "
              f"History: {history_size} snapshots ({history_mb:.1f} MB) | "
              f"Pixels: {pixel_count:,} | "
              f"Grid: {self.grid_width}×{self.grid_height} | "
              f"Time: {abs(self.time_speed):.2f}x ({'REV' if self.time_speed < 0 else 'FWD'}) | "
              f"State: {flow_state}")
    
    def render(self):
        """High-performance rendering using BeastSand approach"""
        # Clear screen
        self.screen.fill(BG_COLOR)
        
        # Get color grid from pixel manager
        color_grid = self.pixel_manager.get_color_grid()
        
        # Use reusable surface (created in __init__)
        # Convert NumPy array to pygame surface (fast!)
        # Note: surfarray expects (width, height, 3) but we have (height, width, 3)
        pygame.surfarray.blit_array(self.grid_surface, color_grid.swapaxes(0, 1))
        
        # Draw flow field visualization if enabled
        if self.show_flow_field:
            self.render_flow_field_visualization(self.grid_surface)
        
        # Scale up to display size (this is the bottleneck - CPU-based scaling)
        scaled_surface = pygame.transform.scale(self.grid_surface, (self.display_width, self.display_height))
        self.screen.blit(scaled_surface, (0, 0))
        
        # Draw UI
        self.render_ui()
        
        # Update display
        pygame.display.flip()
    
    def render_flow_field_visualization(self, surface):
        """Render flow field vectors as arrows/lines"""
        flow_field_array = self.flow_field.get_flow_field()
        
        # Draw every Nth pixel to avoid clutter (adjust spacing as needed)
        spacing = 8  # Draw every 8 pixels
        arrow_length = 6  # Length of arrow in pixels
        
        for y in range(0, self.grid_height, spacing):
            for x in range(0, self.grid_width, spacing):
                # Get flow vector at this position
                vx = flow_field_array[y, x, 0]
                vy = flow_field_array[y, x, 1]
                
                # Skip if vector is too small
                if abs(vx) < 0.1 and abs(vy) < 0.1:
                    continue
                
                # Calculate arrow endpoint
                end_x = int(x + vx * arrow_length)
                end_y = int(y + vy * arrow_length)
                
                # Clamp to surface bounds
                end_x = max(0, min(self.grid_width - 1, end_x))
                end_y = max(0, min(self.grid_height - 1, end_y))
                
                # Draw arrow line (light blue/cyan color)
                pygame.draw.line(surface, (100, 200, 255), (x, y), (end_x, end_y), 1)
                
                # Draw small circle at start point
                pygame.draw.circle(surface, (150, 220, 255), (x, y), 1)
    
    def render_ui(self):
        """Render UI information"""
        y_offset = 10
        
        # Title
        title_text = self.font_large.render("Flowing Pixels (High-Performance)", True, (255, 255, 255))
        self.screen.blit(title_text, (10, y_offset))
        y_offset += 40
        
        # Status
        if self.time_speed < 0:
            status_text = self.font_medium.render("Status: REWINDING", True, (255, 150, 100))
        elif self.pixel_manager.flowing:
            status_text = self.font_medium.render("Status: FLOWING", True, (100, 255, 100))
        elif self.pixel_manager.reversing:
            status_text = self.font_medium.render("Status: RESTORING", True, (255, 200, 100))
        elif self.time_speed == 0:
            status_text = self.font_medium.render("Status: FROZEN", True, (150, 150, 150))
        else:
            status_text = self.font_medium.render("Status: IDLE", True, (200, 200, 200))
        self.screen.blit(status_text, (10, y_offset))
        y_offset += 30
        
        # Pixel count
        pixel_count = self.pixel_manager.get_pixel_count()
        count_text = self.font_medium.render(f"Pixels: {pixel_count:,}", True, (255, 255, 255))
        self.screen.blit(count_text, (10, y_offset))
        y_offset += 30
        
        # History info
        history_index, history_size = self.pixel_manager.get_history_info()
        if history_size > 0:
            history_text = self.font_medium.render(f"History: {history_index}/{history_size}", True, (200, 200, 255))
            self.screen.blit(history_text, (10, y_offset))
            y_offset += 30
        
        # Pattern name (sliders show Flow Speed, Flow Strength, and Time Speed)
        pattern_names = {
            FlowPattern.PERLIN: "Perlin Noise",
            FlowPattern.SPIRAL: "Spiral",
            FlowPattern.ZERO_GRAVITY: "Zero Gravity",
            FlowPattern.GRAVITY_WELL: "Gravity Well",
            FlowPattern.WIND: "Wind",
            FlowPattern.EXPLOSION: "Explosion",
            FlowPattern.BLACK_HOLE: "Black Hole",
            FlowPattern.VORTEX: "Vortex",
            FlowPattern.SHOCK_WAVE: "Shock Wave",
            FlowPattern.WAVY_LINES: "Wavy Lines"
        }
        pattern_text = self.font_medium.render(f"Pattern: {pattern_names[self.flow_field.pattern]}", True, (255, 255, 255))
        self.screen.blit(pattern_text, (10, y_offset))
        y_offset += 40
        
        # Controls (sliders handle Flow Speed, Flow Strength, and Time Speed)
        controls = [
            "SPACE - Start/Stop Flow",
            "I - Import Image",
            "1-9 - Change Pattern",
            "R - Toggle Reverse",
            "P - Pixelated Mode",
            "F - Flow Field View",
            "F11 - Fullscreen",
            "C - Clear Pixels",
            "ESC - Quit"
        ]
        
        control_y = self.display_height - len(controls) * 22 - 10
        for control in controls:
            control_text = self.font_small.render(control, True, (180, 180, 180))
            self.screen.blit(control_text, (10, control_y))
            control_y += 22
        
        # Performance (right side, top-aligned)
        fps_text = self.font_small.render(f"FPS: {self.current_fps:.1f}", True, (100, 255, 100))
        fps_x = self.display_width - fps_text.get_width() - 10
        self.screen.blit(fps_text, (fps_x, 10))
        
        memory_text = self.font_small.render(f"Memory: {self.memory_usage:.1f} MB", True, (100, 255, 100))
        memory_x = self.display_width - memory_text.get_width() - 10
        self.screen.blit(memory_text, (memory_x, 30))
        
        # Grid info
        grid_text = self.font_small.render(f"Grid: {self.grid_width}x{self.grid_height}", True, (150, 150, 150))
        grid_x = self.display_width - grid_text.get_width() - 10
        self.screen.blit(grid_text, (grid_x, 50))
        
        # Draw sliders and preset selector
        self.slider_flow_speed.draw(self.screen, self.font_small)
        self.slider_flow_strength.draw(self.screen, self.font_small)
        self.slider_time_speed.draw(self.screen, self.font_small)
        self.ratio_preset_selector.draw(self.screen, self.font_small)
        
        # Update slider values to match current settings (in case changed by keys)
        self.slider_flow_speed.value = self.pixel_manager.flow_speed
        self.slider_flow_strength.value = self.flow_field.strength
        self.slider_time_speed.value = self.time_speed
    
    def run(self):
        """Main game loop"""
        dt = 1.0 / FPS  # Target frame time
        
        while self.running:
            # Handle events
            self.handle_events()
            
            # Update
            actual_dt = self.clock.tick(FPS) / 1000.0
            self.update(actual_dt)
            
            # Render
            self.render()
        
        pygame.quit()


def main():
    """Entry point"""
    # Optimized for Intel Core Ultra 7 265KF (20 cores) + RTX 5070 Ti + 64GB RAM
    # Higher grid resolution for better quality with this powerful hardware
    app = FlowingPixelsApp(
        display_width=DISPLAY_WIDTH,
        display_height=DISPLAY_HEIGHT,
        grid_width=GRID_WIDTH,  # 640×360 internal grid (original working setting)
        grid_height=GRID_HEIGHT  # Scaled to display resolution for smooth rendering
    )
    app.run()


if __name__ == "__main__":
    main()
