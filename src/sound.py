import pygame
import threading

class SoundPlayer:
    def __init__(self, sound_path):
        pygame.mixer.init()
        self.sound = pygame.mixer.Sound(sound_path)

    def play(self):
        # 別スレッドで再生
        threading.Thread(target=self.sound.play, daemon=True).start()
