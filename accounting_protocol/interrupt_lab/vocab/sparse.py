"""Use fewer mapped reads per wave of vocabulary tiles."""
from bulk import Projection
from common import HERE

FILES = [HERE/"relay.py",HERE/"bulk.py"]
CONFIGS = {"k": (128,128,4,5,16), "q32": (128,128,4,5,32), "q64": (128,128,4,5,64),
           "q128": (128,128,4,5,128), "r64": (128,128,4,4,64), "r128": (128,128,4,4,128)}
