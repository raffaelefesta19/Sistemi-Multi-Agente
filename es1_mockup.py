import random

# An example of patrol function
# It assigns patrol unit to subareas at random
def patrol1(t, s, env):
    return {i:random.randint(0, env['m']-1) for i in range(env['n'])}

# Another example of patrol function
# Deterministically assigns i-th patrol unit to subareas t+s+i mod m
def patrol2(t, s, env):
    return {i:(t+s+i) % env['m'] for i in range (env['n'])}

# The schedule function decide which patrolling function to use based on input parameters
def schedule(env):
    # Based on value of parameters, we choose which patrolling function to use. E.g., we can choose patrol2 if n = m-1 and patrol1 otherwise
    if env['n'] < env['m']-1:
        return patrol1
    else:
        return patrol2
