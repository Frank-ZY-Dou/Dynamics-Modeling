"""Font selection for the two-camera force overlay."""
from pathlib import Path
from PIL import ImageFont
from functools import lru_cache
@lru_cache(None)
def face(n,bold=False,mono=False):
    fn='DejaVuSans'+('Mono' if mono else '')+('-Bold' if bold else '')+'.ttf'
    for p in [Path('/usr/share/fonts/truetype/dejavu')/fn,Path('/usr/share/fonts/dejavu')/fn,Path(fn)]:
        try:return ImageFont.truetype(str(p),n)
        except OSError:pass
    return ImageFont.load_default(size=n)
