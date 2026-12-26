import random,functools
from agent import QLearningAgent
from environment import TicTacToe
a=QLearningAgent.load('models/q_table.pkl')
L=[(0,1,2),(3,4,5),(6,7,8),(0,3,6),(1,4,7),(2,5,8),(0,4,8),(2,4,6)]
def won(b,p):return any(all(b[i]==p for i in l) for l in L)
@functools.lru_cache(None)
def v(b,p):
    if won(b,-p):return -1
    if 0 not in b:return 0
    return max(-v(b[:i]+(p,)+b[i+1:],-p) for i in range(9) if b[i]==0)
def run(n,me,opp):
    random.seed(123);r=[0,0,0];e=TicTacToe()
    for g in range(n):
        e.reset();l=1 if g%2==0 else -1;p=1;done=False
        while not done:
            legal=e.legal_actions();b=tuple(int(x) for x in e.state())
            if p==l: act=a.choose_action(e.state(),legal,player=l) if me=='q' else random.choice(legal)
            elif opp=='rand': act=random.choice(legal)
            else:
                s={i:-v(b[:i]+(p,)+b[i+1:],-p) for i in legal};act=random.choice([i for i in s if s[i]==max(s.values())])
            _,done,w=e.step(act,p);p*=-1
        r[0 if w==l else 1 if w==0 else 2]+=1
    print(me,opp,[round(100*x/n,1) for x in r])
print('player, opponent, [win%, draw%, loss%]');run(20000,'r','rand');run(2000,'q','perfect')