"""Keep the original C21 budgets and internal comparisons. Recompute the
other side of the decision using disjoint catalog partitions from C23."""
from outside_packet import main,threadpool_limits,D as ROOT
D=ROOT/'events'
JOIN=D/'local.npz'
SEND=D/'opportunity.npy'
REPLY=D/'stable.npz'
DEST=D/'locked.npz'
REPORT=D/'report.json'
if __name__=='__main__':
    D.mkdir(exist_ok=True)
    with threadpool_limits(2):
        main()
        main(JOIN,SEND,events=True)
