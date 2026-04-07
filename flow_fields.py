"""
Flow field generation using Perlin noise and mathematical patterns - High Performance Version

OPTIMIZATIONS:
- Parallel processing enabled (parallel=True, prange()) on all flow field generation functions
- Uses multiple CPU cores for faster flow field computation
- All 5 generate_*_flow_field() functions are parallelized
"""
import math
import numpy as np
from numba import jit, prange
from typing import Optional
from enum import Enum


class FlowPattern(Enum):
    """Different flow field patterns"""
    PERLIN = 0
    SPIRAL = 1
    ZERO_GRAVITY = 2  # No default flow - mouse-based interaction only
    GRAVITY_WELL = 3
    WIND = 4
    EXPLOSION = 5
    BLACK_HOLE = 6
    VORTEX = 7
    SHOCK_WAVE = 8
    WAVY_LINES = 9


@jit(nopython=True, cache=True)
def perlin_noise_2d(x: float, y: float, permutation):
    """Numba-optimized 2D Perlin noise"""
    # Grid coordinates
    X = int(x) & 255
    Y = int(y) & 255
    
    # Relative coordinates
    x -= int(x)
    y -= int(y)
    
    # Fade function
    def fade(t):
        return t * t * t * (t * (t * 6 - 15) + 10)
    
    u = fade(x)
    v = fade(y)
    
    # Hash coordinates
    A = permutation[X] + Y
    AA = permutation[A]
    AB = permutation[A + 1]
    B = permutation[X + 1] + Y
    BA = permutation[B]
    BB = permutation[B + 1]
    
    # Gradient function
    def grad(h, x, y):
        h = h & 3
        u = x if (h & 1) == 0 else -x
        v = y if (h & 2) == 0 else -y
        return u + v
    
    # Linear interpolation
    def lerp(a, b, t):
        return a + t * (b - a)
    
    # Blend gradients
    return lerp(
        lerp(grad(permutation[AA], x, y),
             grad(permutation[BA], x - 1, y), u),
        lerp(grad(permutation[AB], x, y - 1),
             grad(permutation[BB], x - 1, y - 1), u),
        v
    )


@jit(nopython=True, parallel=True, cache=True)
def generate_perlin_flow_field(flow_field, width, height, scale, strength, time, permutation):
    """Generate Perlin noise-based flow field using Numba with parallel processing"""
    for y in prange(height):
        for x in range(width):
            nx = x * scale
            ny = y * scale
            
            # Sample noise at two offsets
            angle1 = perlin_noise_2d(nx, ny + time, permutation) * math.pi * 2
            angle2 = perlin_noise_2d(nx + time, ny, permutation) * math.pi * 2
            
            # Combine angles
            angle = (angle1 + angle2) / 2
            
            # Convert to velocity vector
            vx = math.cos(angle) * strength
            vy = math.sin(angle) * strength
            
            flow_field[y, x, 0] = vx
            flow_field[y, x, 1] = vy


@jit(nopython=True, parallel=True, cache=True)
def generate_spiral_flow_field(flow_field, width, height, strength):
    """Generate spiral flow field using Numba with parallel processing"""
    center_x = width / 2.0
    center_y = height / 2.0
    
    for y in prange(height):
        for x in range(width):
            dx = x - center_x
            dy = y - center_y
            
            # Calculate angle around center
            angle = math.atan2(dy, dx) + math.pi / 2
            distance = math.sqrt(dx * dx + dy * dy)
            
            # Add rotation based on distance
            rotation = distance * 0.01
            angle += rotation
            
            vx = math.cos(angle) * strength
            vy = math.sin(angle) * strength
            
            flow_field[y, x, 0] = vx
            flow_field[y, x, 1] = vy


@jit(nopython=True, parallel=True, cache=True)
def generate_zero_gravity_flow_field(flow_field, width, height, strength, time):
    """Generate zero-gravity flow field - no default flow (all zeros)"""
    # Zero gravity means no flow field by default
    # Flow will be added via mouse interaction
    for y in prange(height):
        for x in range(width):
            flow_field[y, x, 0] = 0.0
            flow_field[y, x, 1] = 0.0


@jit(nopython=True, parallel=True, cache=True)
def generate_gravity_well_flow_field(flow_field, width, height, strength):
    """Generate gravity well flow field using Numba with parallel processing"""
    center_x = width / 2.0
    center_y = height / 2.0
    
    for y in prange(height):
        for x in range(width):
            dx = center_x - x
            dy = center_y - y
            distance = math.sqrt(dx * dx + dy * dy) + 1.0  # Avoid division by zero
            
            vx = (dx / distance) * strength
            vy = (dy / distance) * strength
            
            flow_field[y, x, 0] = vx
            flow_field[y, x, 1] = vy


@jit(nopython=True, parallel=True, cache=True)
def generate_wind_flow_field(flow_field, width, height, strength, time, permutation):
    """Generate wind flow field using Numba with parallel processing"""
    wind_angle = time * 0.5
    
    for y in prange(height):
        for x in range(width):
            # Add variation using noise
            variation = perlin_noise_2d(x * 0.1, y * 0.1 + time, permutation) * 0.3
            angle = wind_angle + variation
            
            vx = math.cos(angle) * strength
            vy = math.sin(angle) * strength
            
            flow_field[y, x, 0] = vx
            flow_field[y, x, 1] = vy


@jit(nopython=True, parallel=True, cache=True)
def generate_explosion_flow_field(flow_field, width, height, strength, time):
    """Generate explosion flow field - outward radial flow from center"""
    center_x = width / 2.0
    center_y = height / 2.0
    
    for y in prange(height):
        for x in range(width):
            dx = x - center_x
            dy = y - center_y
            distance = math.sqrt(dx * dx + dy * dy) + 0.1  # Avoid division by zero
            
            # Outward radial flow
            vx = (dx / distance) * strength
            vy = (dy / distance) * strength
            
            # Add time-based expansion
            expansion = 1.0 + time * 0.1
            vx *= expansion
            vy *= expansion
            
            flow_field[y, x, 0] = vx
            flow_field[y, x, 1] = vy


@jit(nopython=True, parallel=True, cache=True)
def generate_black_hole_flow_field(flow_field, width, height, strength, time):
    """Generate black hole flow field - central orb with orbiting ring (accretion disk)"""
    center_x = width / 2.0
    center_y = height / 2.0
    
    # Ring parameters
    ring_radius = min(width, height) * 0.15  # Radius of the accretion disk ring
    orb_radius = min(width, height) * 0.05  # Radius of central orb
    
    for y in prange(height):
        for x in range(width):
            dx = x - center_x
            dy = y - center_y
            distance = math.sqrt(dx * dx + dy * dy) + 0.1
            angle = math.atan2(dy, dx)
            
            # Central orb: very strong inward pull
            if distance < orb_radius:
                # Strong radial pull toward center
                radial_strength = strength * 15.0
                vx = -dx / distance * radial_strength
                vy = -dy / distance * radial_strength
            else:
                # Calculate ring influence (Gaussian falloff around ring radius)
                ring_distance = abs(distance - ring_radius)
                ring_width = min(width, height) * 0.08
                ring_factor = math.exp(-(ring_distance * ring_distance) / (2.0 * ring_width * ring_width))
                
                # Radial pull (stronger closer to center, but reduced in ring area)
                radial_pull_strength = strength * (5.0 / (distance * 0.1 + 1.0))
                radial_pull_strength *= (1.0 - ring_factor * 0.3)  # Reduce pull in ring area
                
                # Ring rotation (tangential component, strongest at ring radius)
                rotation_strength = strength * 3.0 * ring_factor
                rotation_strength += strength * 0.5 * (1.0 / (distance * 0.15 + 1.0))  # Background rotation
                
                # Combine radial pull and rotation
                vx_radial = -dx / distance * radial_pull_strength
                vy_radial = -dy / distance * radial_pull_strength
                
                # Tangential (rotating) component
                vx_rot = -math.sin(angle) * rotation_strength
                vy_rot = math.cos(angle) * rotation_strength
                
                vx = vx_radial + vx_rot
                vy = vy_radial + vy_rot
            
            flow_field[y, x, 0] = vx
            flow_field[y, x, 1] = vy


@jit(nopython=True, parallel=True, cache=True)
def generate_vortex_flow_field(flow_field, width, height, strength, time):
    """Generate vortex flow field - rotating flow around center"""
    center_x = width / 2.0
    center_y = height / 2.0
    
    for y in prange(height):
        for x in range(width):
            dx = x - center_x
            dy = y - center_y
            distance = math.sqrt(dx * dx + dy * dy) + 0.1
            
            # Tangential (rotating) flow
            angle = math.atan2(dy, dx) + math.pi / 2 + time * 0.5
            vortex_strength = strength * (1.0 / (distance * 0.05 + 1.0))
            
            vx = math.cos(angle) * vortex_strength
            vy = math.sin(angle) * vortex_strength
            
            flow_field[y, x, 0] = vx
            flow_field[y, x, 1] = vy


@jit(nopython=True, parallel=True, cache=True)
def generate_shock_wave_flow_field(flow_field, width, height, strength, time):
    """Generate shock wave pulse flow field - repeating expanding pulses from center"""
    center_x = width / 2.0
    center_y = height / 2.0
    
    # Pulse parameters
    pulse_period = 2.0  # Time between pulses
    pulse_speed = 50.0  # Speed of pulse expansion
    max_pulse_distance = math.sqrt(width * width + height * height)  # Maximum distance
    
    for y in prange(height):
        for x in range(width):
            dx = x - center_x
            dy = y - center_y
            distance = math.sqrt(dx * dx + dy * dy) + 0.1
            
            # Create repeating pulses using sine wave
            pulse_phase = (time % pulse_period) / pulse_period * 2.0 * math.pi
            pulse_amplitude = (math.sin(pulse_phase) + 1.0) * 0.5  # 0 to 1
            
            # Calculate pulse position (expanding from center)
            pulse_radius = pulse_amplitude * pulse_speed * pulse_period
            pulse_distance = abs(distance - pulse_radius)
            
            # Create pulse effect - strongest at pulse front (Gaussian falloff)
            pulse_width = 20.0  # Width of pulse front
            pulse_strength = strength * math.exp(-(pulse_distance * pulse_distance) / (2.0 * pulse_width * pulse_width))
            pulse_strength *= pulse_amplitude  # Fade in/out with pulse cycle
            
            # Outward radial flow (push outward from center)
            if distance > 0.1:
                vx = (dx / distance) * pulse_strength
                vy = (dy / distance) * pulse_strength
            else:
                vx = 0.0
                vy = 0.0
            
            flow_field[y, x, 0] = vx
            flow_field[y, x, 1] = vy


@jit(nopython=True, parallel=True, cache=True)
def generate_wavy_lines_flow_field(flow_field, width, height, strength, time):
    """Generate wavy lines flow field - horizontal waves across screen"""
    for y in prange(height):
        for x in range(width):
            # Horizontal wave pattern
            wave_x = math.sin(y * 0.1 + time * 2.0) * strength * 0.8
            wave_y = math.cos(x * 0.15 + time * 1.5) * strength * 0.3
            
            # Add vertical variation
            vertical_wave = math.sin(x * 0.2 + y * 0.1 + time) * strength * 0.2
            
            flow_field[y, x, 0] = wave_x + vertical_wave
            flow_field[y, x, 1] = wave_y


class FlowFieldGenerator:
    """High-performance flow field generation using Numba JIT"""
    
    def __init__(self, width: int, height: int, seed: Optional[int] = None):
        self.width = width
        self.height = height
        self.pattern = FlowPattern.PERLIN
        self.time = 0.0
        self.scale = 0.02
        self.strength = 1.0
        self.time_speed = 1.0  # Time speed multiplier (0.0 = stopped, 10.0 = 10x, negative = reverse)
        
        # Flow field storage (height, width, 2) for (vx, vy)
        self.flow_field = np.zeros((height, width, 2), dtype=np.float32)
        
        # Perlin noise permutation table (for Numba compatibility)
        if seed is not None:
            np.random.seed(seed)
        self.permutation = np.array(list(range(256)) * 2, dtype=np.int32)
        np.random.shuffle(self.permutation[:256])
        self.permutation[256:512] = self.permutation[0:256]
    
    def set_pattern(self, pattern: FlowPattern):
        """Set the flow field pattern"""
        self.pattern = pattern
    
    def set_scale(self, scale: float):
        """Set the noise scale"""
        self.scale = max(0.001, min(0.1, scale))
    
    def set_strength(self, strength: float):
        """Set the flow strength"""
        self.strength = max(0.0, min(5.0, strength))
    
    def set_time_speed(self, speed: float):
        """Set time speed multiplier (0.0 = stopped, 1.0 = normal, 10.0 = 10x, negative = reverse)"""
        self.time_speed = max(-10.0, min(10.0, speed))
    
    def update(self, dt: float):
        """Update flow field (call each frame)"""
        # Update time based on time_speed multiplier
        self.time += dt * 0.5 * self.time_speed
        
        # Generate flow field based on pattern using Numba-optimized functions
        if self.pattern == FlowPattern.PERLIN:
            generate_perlin_flow_field(self.flow_field, self.width, self.height, 
                                     self.scale, self.strength, self.time, self.permutation)
        elif self.pattern == FlowPattern.SPIRAL:
            generate_spiral_flow_field(self.flow_field, self.width, self.height, self.strength)
        elif self.pattern == FlowPattern.ZERO_GRAVITY:
            generate_zero_gravity_flow_field(self.flow_field, self.width, self.height, self.strength, self.time)
        elif self.pattern == FlowPattern.GRAVITY_WELL:
            generate_gravity_well_flow_field(self.flow_field, self.width, self.height, self.strength)
        elif self.pattern == FlowPattern.WIND:
            generate_wind_flow_field(self.flow_field, self.width, self.height, 
                                   self.strength, self.time, self.permutation)
        elif self.pattern == FlowPattern.EXPLOSION:
            generate_explosion_flow_field(self.flow_field, self.width, self.height, self.strength, self.time)
        elif self.pattern == FlowPattern.BLACK_HOLE:
            generate_black_hole_flow_field(self.flow_field, self.width, self.height, self.strength, self.time)
        elif self.pattern == FlowPattern.VORTEX:
            generate_vortex_flow_field(self.flow_field, self.width, self.height, self.strength, self.time)
        elif self.pattern == FlowPattern.SHOCK_WAVE:
            generate_shock_wave_flow_field(self.flow_field, self.width, self.height, self.strength, self.time)
        elif self.pattern == FlowPattern.WAVY_LINES:
            generate_wavy_lines_flow_field(self.flow_field, self.width, self.height, self.strength, self.time)
    
    def get_flow_vector(self, x: float, y: float) -> tuple:
        """Get flow vector at a specific position"""
        # Clamp coordinates
        x = max(0, min(self.width - 1, int(x)))
        y = max(0, min(self.height - 1, int(y)))
        
        return (self.flow_field[y, x, 0], self.flow_field[y, x, 1])
    
    def get_flow_field(self) -> np.ndarray:
        """Get the flow field array"""
        return self.flow_field
    
    def apply_mouse_flow(self, mouse_x_grid: float, mouse_y_grid: float, mouse_dx: float, mouse_dy: float, radius: float = 50.0, strength: float = 100.0):
        """
        Apply mouse-based flow field to zero-gravity pattern
        Creates circular flow field around mouse position based on mouse movement
        Stays active even when mouse is not moving (just held down)
        
        Args:
            mouse_x_grid: Mouse x position in grid coordinates
            mouse_y_grid: Mouse y position in grid coordinates
            mouse_dx: Mouse movement delta x (direction of drag)
            mouse_dy: Mouse movement delta y (direction of drag)
            radius: Radius of influence
            strength: Flow strength
        """
        if self.pattern != FlowPattern.ZERO_GRAVITY:
            return
        
        # First, zero out the flow field (zero gravity = no default flow)
        self.flow_field.fill(0.0)
        
        # Calculate drag magnitude to determine if mouse is moving
        drag_magnitude = math.sqrt(mouse_dx * mouse_dx + mouse_dy * mouse_dy)
        
        # Create circular flow field based on mouse drag direction
        for y in range(self.height):
            for x in range(self.width):
                dx = x - mouse_x_grid
                dy = y - mouse_y_grid
                distance = math.sqrt(dx * dx + dy * dy)
                
                if distance < radius and distance > 0:
                    # Calculate influence (falloff with distance)
                    influence = 1.0 - (distance / radius)
                    influence = influence * influence  # Quadratic falloff
                    
                    # If mouse is moving, use drag direction; otherwise create radial flow
                    if drag_magnitude > 0.1:  # Mouse is moving
                        # Normalize drag direction
                        drag_nx = mouse_dx / drag_magnitude
                        drag_ny = mouse_dy / drag_magnitude
                        
                        # Combine drag direction with radial component
                        radial_factor = 0.3  # Mix of drag and radial
                        flow_x = (drag_nx * (1.0 - radial_factor) + (dx / distance) * radial_factor) * strength * influence
                        flow_y = (drag_ny * (1.0 - radial_factor) + (dy / distance) * radial_factor) * strength * influence
                    else:
                        # Mouse is held but not moving - create circular/radial flow
                        # Create a gentle circular flow (can be adjusted for different effects)
                        flow_x = (dx / distance) * strength * influence * 0.5  # Radial outward, reduced strength
                        flow_y = (dy / distance) * strength * influence * 0.5
                    
                    self.flow_field[y, x, 0] = flow_x
                    self.flow_field[y, x, 1] = flow_y
