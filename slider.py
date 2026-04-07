"""
Simple slider UI component for pygame
"""
import pygame


class Slider:
    """Simple draggable slider for numeric values"""
    
    def __init__(self, x, y, width, height, min_val, max_val, initial_val, label=""):
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        self.min_val = min_val
        self.max_val = max_val
        self.value = initial_val
        self.label = label
        
        # Slider track colors
        self.track_color = (60, 60, 70)
        self.active_track_color = (80, 120, 200)
        self.handle_color = (150, 150, 170)
        self.handle_hover_color = (200, 200, 220)
        self.handle_size = 20
        
        # State
        self.dragging = False
        self.hovered = False
    
    def get_handle_pos(self):
        """Get the x position of the slider handle"""
        if self.max_val == self.min_val:
            return self.x
        ratio = (self.value - self.min_val) / (self.max_val - self.min_val)
        return self.x + ratio * (self.width - self.handle_size)
    
    def set_value_from_pos(self, x_pos):
        """Set value based on handle position"""
        handle_pos = max(self.x, min(self.x + self.width - self.handle_size, x_pos))
        ratio = (handle_pos - self.x) / (self.width - self.handle_size) if self.width > self.handle_size else 0
        self.value = self.min_val + ratio * (self.max_val - self.min_val)
    
    def contains_point(self, x, y):
        """Check if point is within slider bounds"""
        handle_x = self.get_handle_pos()
        return (self.x <= x <= self.x + self.width and
                self.y <= y <= self.y + self.height)
    
    def handle_contains_point(self, x, y):
        """Check if point is within handle bounds"""
        handle_x = self.get_handle_pos()
        handle_y = self.y + (self.height - self.handle_size) // 2
        return (handle_x <= x <= handle_x + self.handle_size and
                handle_y <= y <= handle_y + self.handle_size)
    
    def handle_event(self, event):
        """Handle pygame events (mouse click, drag, etc.)"""
        if event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:  # Left click
                mouse_x, mouse_y = event.pos
                if self.handle_contains_point(mouse_x, mouse_y):
                    self.dragging = True
                    return True
                elif self.contains_point(mouse_x, mouse_y):
                    # Click on track - jump to position
                    self.set_value_from_pos(mouse_x)
                    self.dragging = True
                    return True
        elif event.type == pygame.MOUSEBUTTONUP:
            if event.button == 1:
                self.dragging = False
        elif event.type == pygame.MOUSEMOTION:
            mouse_x, mouse_y = event.pos
            self.hovered = self.handle_contains_point(mouse_x, mouse_y)
            if self.dragging:
                self.set_value_from_pos(mouse_x)
                return True
        
        return False
    
    def update_hover(self, mouse_x, mouse_y):
        """Update hover state based on mouse position"""
        self.hovered = self.handle_contains_point(mouse_x, mouse_y)
    
    def draw(self, surface, font=None):
        """Draw the slider"""
        # Draw track background
        track_rect = pygame.Rect(self.x, self.y + self.height // 2 - 3, self.width, 6)
        pygame.draw.rect(surface, self.track_color, track_rect)
        pygame.draw.rect(surface, (40, 40, 50), track_rect, 1)
        
        # Draw active track (portion before handle)
        handle_pos = self.get_handle_pos()
        if handle_pos > self.x:
            active_rect = pygame.Rect(self.x, self.y + self.height // 2 - 3, 
                                     handle_pos - self.x + self.handle_size // 2, 6)
            pygame.draw.rect(surface, self.active_track_color, active_rect)
        
        # Draw handle
        handle_x = handle_pos
        handle_y = self.y + (self.height - self.handle_size) // 2
        handle_color = self.handle_hover_color if self.hovered or self.dragging else self.handle_color
        handle_rect = pygame.Rect(handle_x, handle_y, self.handle_size, self.handle_size)
        pygame.draw.rect(surface, handle_color, handle_rect)
        pygame.draw.rect(surface, (100, 100, 120), handle_rect, 2)
        
        # Draw label and value
        if font and self.label:
            label_text = font.render(f"{self.label}: {self.value:.2f}", True, (255, 255, 255))
            surface.blit(label_text, (self.x, self.y - 20))