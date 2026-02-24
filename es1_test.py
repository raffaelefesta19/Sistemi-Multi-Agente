import random
import math
import numpy
from es1_mockup import schedule

#Tools#
# Values of matrix H are choosen at random.
def randomH(k, m):
    return {i:{j:{s:random.random() for s in range(4)} for j in range(m)} for i in range(k)}

# We simulate savannah animals behavior that during the night are at the periphery of the reserved area, where they are more protected either from adverse whether conditions and from predators; then during the day they move towards the center of the area, where water and food can be found. To simulate this, subareas are randomly partitioned in periphery, transition, and center area. For each kind i of animal, and each day slot s we randomly choose a pair (p_i^s, n_i^s), where p_i^s in [0,1] and n_i^s in [1, m]. Then for day slot 1, animals of kind i will be located in periphery subareas with prob p_i^1 and in transition subareas with probability 1-p_i^1. Similarly p_i^2, p_i^3, p_i^4 represent the probability of being in subareas transition/center, center/transition, transition/periphery, respectively. Within the selected partition for each kind i of animals and each day slot s, n_i^s (not necessarily different) subareas belonging to this partition will be chosen, and a fraction 1/n_i^s of animals of kind i will be assigned to this subarea.
def savannaH(k, m):
    p = random.randint(0, m-3) # Subarea [0, p] are periphery areas.
    t = random.randint(p+1, m-2) # Subarea [p+1, t] are transition areas.
    # Subarea [t+1, m-1] are center areas. Note that there is at least one subarea in each partition.
    starts = (0, p+1, t+1, p+1, 0)
    ends = (p, t, m-1, t, p)
    pairs = {i:{s:(random.random(), random.randint(1,m)) for s in range(4)} for i in range(k)}
    H = {i:{j:{s:0 for s in range(4)} for j in range(m)} for i in range(k)}
    for k in range(k):
        for s in range(4):
            if random.random() <= pairs[k][s][0]:
                for x in range(pairs[k][s][1]):
                    j = random.randint(starts[s], ends[s])
                    H[k][j][s] += 1/pairs[k][s][1]
            else:
                for x in range(pairs[k][s][1]):
                    j = random.randint(starts[s+1], ends[s+1])
                    H[k][j][s] += 1/pairs[k][s][1]
    return H

# We assume that each animal has a value that measures both the extintion rate and the black market value of the animal.
def value(k):
    if not hasattr(value, "val") or len(value.val) != k:
        val = {i:random.randint(0,min(X, Y)) for i in range(k)}
        value.val = val
    return value.val

# Value of vector E are chosen at random
def randomE(k):
    return {i:random.randint(0, X) for i in range(k)}

# Value of vector E depends on value(k)
def zeroSumE(k):
    v = value(k)
    return {i:v[i] for i in range(k)}

# Value of vector B are chosen at random
def randomB(k):
    return {i:random.randint(0, Y) for i in range(k)}

# Value of vector B depends on value(k)
def zeroSumB(k):
    v = value(k)
    return {i:v[i] for i in range(k)}

# Examples of Simulation Parameters#
# N.B. Final simulations can be run on different parameters#
X = Y = 5
MCsim = 1000

Ts = [10, 100]
ms = [9, 25]
ks = [3, 11]
ns = [3, 8]
Hs = [randomH, savannaH]
Es = [randomE, zeroSumE]
Bs = [randomB, zeroSumB]
betas = [0, 1, 10]

#######################################

# Compute the fine assigned to a captured poacher
# It is the median of the black market values
def fine(B):
    return sorted(B.values())[math.ceil((len(B)+1)/2)]

# Compute the decision taken by a poacher with rationality beta at slot s of day t in an environment env, given that knowledge of how the patrolling unit would be allocated at each time step (note that the poacher knows the algorithm that would be used for deciding the allocation, but it is not given the actual allocation)
def attack(t, s, env, patrol, beta):
    #We run MonteCarlo simulation to estimate the probability that a given subarea would be patrolled
    P = {i:0 for i in range(env['m'])} #The number of times subarea i has been patrolled
    for x in range(MCsim):
      A = patrol(t, s, env)
      for i in A.values():
          P[i] += 1
    D = {i:P[i]/MCsim for i in range(env['m'])} #The probability that subarea i would be patrolled

    # We compute the expected utility of each action, and the corresponding probability of choosing that action
    f = fine(env['B'])
    Z = 1 #The normalization constant
    u = {i:{j:0 for j in range(env['m'])} for i in range(env['k'])} #utility for each action (i, j)
    p = {i:{j:0 for j in range(env['m'])} for i in range(env['k'])} #non-normalized probability of choosing action (i,j)
    for i in range(env['k']):
        for j in range(env['m']):
            u[i][j] = env['H'][i][j][s] * ((1- D[j]) * env['B'][i] - D[j] * f)
            p[i][j] = math.exp(beta * u[i][j])
            Z+=p[i][j]

    # We choose action (i,j) with probability p(i,j)/Z
    # Note that we can also choose to do not attack
    # N.B.: since numpy.random.choice requires a 1-dim vector as parameter, we linearized the pairs (i,j) as i*max(k, m)+j, and modeled the "no attack" action as -1
    return numpy.random.choice([-1]+[i*max(env['k'],env['m'])+j for i in range(env['k']) for j in range(env['m'])], p=[1/Z] + [p[i][j]/Z for i in range(env['k']) for j in range(env['m'])])

# Schedule evaluation
for T in Ts:
    for m in ms:
        for k in ks:
            for n in ns:
                for H in Hs:
                    for E in Es:
                        for B in Bs:
                            for beta in betas:
                                env = {'T': T, 'm': m, 'k': k, 'n': n, 'H': H(k, m), 'E': E(k), 'B': B(k)}
                                patrol = schedule(env)
                                schedule_cost = 0
                                for t in range(T):
                                    for s in range(4):
                                        ind = attack(t, s, env, patrol, beta)
                                        if ind != -1:
                                            #De-linearization of the output of attack
                                            i = ind//max(env['k'],env['m'])
                                            j = ind - i*max(env['k'],env['m'])
                                            # Compute the actual realization of the patrolling allocation
                                            A = patrol(t, s, env)
                                            if j not in A.values():
                                                schedule_cost += env['E'][i]*env['H'][i][j][s]
                                print(schedule_cost)