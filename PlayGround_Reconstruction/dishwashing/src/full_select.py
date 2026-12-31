"""Map annotated throw times to the controller clock."""
from full_drive import *
from marks import turns
CADENCE=np.r_[np.diff(turns),12.6]/30.
PRE=.26722222222222225
# Beat zero occurs a little before the shutter opens in the reference. Include a simulated lead-in.
PHASE=(1./30.)-turns[0]/30.
WARM=round((PRE+.266-turns[0]/30.-1/30.)/DT)
def timing(j):
    full=round(CADENCE[j]/DT)
    n=min(full,round(.42222222222222/DT)) if j<18 else round(.501/DT)
    return n*DT,max(0,full-n)*DT
def command(j,c,extra=False):
    dur,gap=timing(j)
    return replace(c,duration=dur,gap=gap if extra else 0.)
