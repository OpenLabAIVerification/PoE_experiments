"""Depth, width and polling stride sweep of the same TMA kernel."""
from bulk import Projection
from common import HERE

FILES = [HERE/"relay.py",HERE/"bulk.py"]
CONFIGS = {"u": (64,128,4,3,32), "v": (64,128,4,4,64),
           "w": (64,256,4,2,32), "x": (64,256,4,3,32),
           "y": (64,256,4,4,32), "z": (128,128,4,3,16),
           "j": (128,128,4,4,32), "k": (128,128,4,5,16),
           "l": (128,128,8,4,16), "m": (128,256,4,2,16)}
