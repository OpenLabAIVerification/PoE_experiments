"""Trade smaller polling intervals against narrower vocabulary tiles."""
from bulk import Projection
from common import HERE

FILES = [HERE/"relay.py",HERE/"bulk.py"]
CONFIGS = {"k": (128,128,4,5,16), "p8": (128,128,4,5,8), "p4": (128,128,4,5,4),
           "n32": (64,128,4,5,32), "n16": (64,128,4,5,16), "n8": (64,128,4,5,8)}
