"""Renders the 3D view to files without opening a visible window (used for checking)."""
import os, sys
import pygame, numpy as np
from PIL import Image
from prove_positions import *


def open_hidden(size):
    pygame.display.init()
    A = pygame.display.gl_set_attribute
    A(pygame.GL_CONTEXT_MAJOR_VERSION, 3); A(pygame.GL_CONTEXT_MINOR_VERSION, 3)
    A(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
    A(pygame.GL_DEPTH_SIZE, 24); A(pygame.GL_MULTISAMPLEBUFFERS, 1); A(pygame.GL_MULTISAMPLESAMPLES, 4)
    pygame.display.set_mode(size, pygame.OPENGL | pygame.DOUBLEBUF | pygame.HIDDEN)


def boot():
    rom = HERE.parent / "SHININGF_U.68K"
    core = Core(rom, HERE / "saves")
    rd = Reader(core, rom)
    start_battle(core)
    return core, rd
