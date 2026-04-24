import torch

from collections import defaultdict


# 行动影响环境

class GridWorld:
    def __init__(self):
        self.action_space=[0,1,2,3]
        地图
        self.reward_map=torch.tensor(
            [[0, 0, 0, 1.0],
             [0, 0, 0, -1.0],
             [0, 0, 0, 0]]
        )
        self.mask=torch.tensor(
            [[1,1,1,1],
             [1,0,1,1],
             [1,1,1,1]]
        )
        self.height,self.width=self.reward_map.shape
        self.goal=(0,3)
        self.wall=(1,1)
        self.start=(2,0)
        self.V=torch.zeros([3,4])
        self.pi=defaultdict(lambda :{0:0.25,1:0.25,2:0.25,3:0.25})
        self.action_meaning=[(0,1),(0,-1),(-1,0),(1,0)]
        self.gamma=0.9
        self.status=[]
        self.epsilon=10e-5
        self.status = self.init_status()
    
    def init_status(self):
        """返回所有状态的列表"""
        states = []
        for h in range(self.height):
            for w in range(self.width):
                if self.mask[h, w] == 1:  # 只添加非墙的状态
                    states.append((h, w))
        self.status=states
        return states

    def next_state(self,state,action):
        nx,ny=state[0]+self.action_meaning[action][0],state[1]+self.action_meaning[action][1]
        if (nx<0 or nx>=self.height) or (ny<0 or ny>=self.width):
            new_state=state
        elif (nx,ny)==self.wall:
            new_state=state
        else:
            new_state=(nx,ny)
        return new_state

    def get_reward(self,state):
        return self.reward_map[state]

    def eval_one_step(self):
        for state in self.status:
            if state==self.goal:
                continue
            action_probs=self.pi[state]
            new_w=0
            for action,action_prob in action_probs.items():
                next_state=self.next_state(state,action)
                r=self.get_reward(next_state)
                new_w+=action_prob*(r+self.gamma*self.V[next_state])
            self.V[state]=new_w
        return self.V

    def policy_eval(self):
        while True:
            old_V=self.V.clone()
            V=self.eval_one_step()
            delta=0
            for state in self.status:
                diff=abs(self.V[state].item()-old_V[state].item())
                if diff>delta:
                    delta=diff

            if delta<self.epsilon:
                break
        return V


env=GridWorld()
print(env.reward_map)
print(env.V)
res=env.policy_eval()
print(res)




