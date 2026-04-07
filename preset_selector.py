"""
Preset selector UI component for aspect ratio/resolution presets
"""
import pygame


class PresetSelector:
    """Button-based preset selector with 7 preset options"""
    
    def __init__(self, x, y, width, height, presets, default_index=3, label="", vertical=True):
        """
        Args:
            x, y: Position
            width, height: Size of each button (vertical) or total selector (horizontal)
            presets: List of (label, value) tuples
            default_index: Which preset is default (0-indexed, middle = 3)
            label: Label text
            vertical: If True, buttons stack vertically; if False, horizontally
        """
        self.x = x
        self.y = y
        self.presets = presets  # List of (label, value) tuples
        self.current_index = default_index
        self.label = label
        self.vertical = vertical
        
        # Calculate button dimensions
        if vertical:
            # Vertical layout: width and height are per-button
            self.button_width = width
            self.button_height = height
            self.total_width = width
            self.total_height = height * len(presets)
        else:
            # Horizontal layout: width and height are total
            self.button_width = width // len(presets)
            self.button_height = height
            self.total_width = width
            self.total_height = height
        
        # Colors
        self.button_color = (60, 60, 70)
        self.button_hover_color = (80, 80, 90)
        self.button_active_color = (80, 120, 200)
        self.button_border_color = (100, 100, 120)
        self.text_color = (255, 255, 255)
    
    def get_preset_value(self):
        """Get current preset value"""
        return self.presets[self.current_index][1]
    
    def get_preset_label(self):
        """Get current preset label"""
        return self.presets[self.current_index][0]
    
    def set_preset(self, index):
        """Set current preset by index"""
        if 0 <= index < len(self.presets):
            self.current_index = index
    
    def get_button_rect(self, index):
        """Get rectangle for button at index"""
        if self.vertical:
            # Vertical layout: stack buttons vertically
            button_x = self.x
            button_y = self.y + index * self.button_height
        else:
            # Horizontal layout: arrange buttons horizontally
            button_x = self.x + index * self.button_width
            button_y = self.y
        return pygame.Rect(button_x, button_y, self.button_width, self.button_height)
    
    def handle_event(self, event):
        """Handle pygame events"""
        if event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:  # Left click
                mouse_x, mouse_y = event.pos
                for i in range(len(self.presets)):
                    button_rect = self.get_button_rect(i)
                    if button_rect.collidepoint(mouse_x, mouse_y):
                        self.current_index = i
                        return True
        return False
    
    def get_hovered_button(self, mouse_x, mouse_y):
        """Get index of hovered button, or None"""
        for i in range(len(self.presets)):
            button_rect = self.get_button_rect(i)
            if button_rect.collidepoint(mouse_x, mouse_y):
                return i
        return None
    
    def draw(self, surface, font_small=None):
        """Draw the preset selector"""
        mouse_x, mouse_y = pygame.mouse.get_pos()
        hovered_index = self.get_hovered_button(mouse_x, mouse_y)
        
        # Draw label if provided (only for vertical layout, positioned to the left)
        if self.label and font_small and self.vertical:
            label_text = font_small.render(self.label, True, self.text_color)
            # Position label to the left of the buttons
            surface.blit(label_text, (self.x - label_text.get_width() - 10, self.y + 5))
        
        # Draw buttons
        for i in range(len(self.presets)):
            button_rect = self.get_button_rect(i)
            
            # Choose color
            if i == self.current_index:
                color = self.button_active_color
            elif hovered_index == i:
                color = self.button_hover_color
            else:
                color = self.button_color
            
            # Draw button (square buttons)
            pygame.draw.rect(surface, color, button_rect)
            pygame.draw.rect(surface, self.button_border_color, button_rect, 2)
            
            # Draw preset number/text (use number for vertical compact layout)
            if font_small:
                if self.vertical:
                    # For vertical layout, show number (1-7) or first 2 chars
                    if self.button_width >= 30:
                        # Use number
                        number_text = str(i + 1)
                        text_surf = font_small.render(number_text, True, self.text_color)
                    else:
                        # Use first 2 chars
                        preset_label = self.presets[i][0][:2]
                        text_surf = font_small.render(preset_label, True, self.text_color)
                else:
                    # Horizontal layout: use label
                    preset_label = self.presets[i][0]
                    if len(preset_label) > 6:
                        preset_label = preset_label[:6]
                    text_surf = font_small.render(preset_label, True, self.text_color)
                
                text_x = button_rect.centerx - text_surf.get_width() // 2
                text_y = button_rect.centery - text_surf.get_height() // 2
                surface.blit(text_surf, (text_x, text_y))