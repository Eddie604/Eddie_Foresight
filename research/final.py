from run import main
from reserve import extra
arms=extra+['probe.'+m for m in ('live','uniform','reverse','fixed','force','one','blind','pair')]
if __name__=='__main__':main(['closure'],arms)
