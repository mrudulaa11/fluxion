# Lorenz attractor: the classic chaotic system
param sigma = 10 in [0, 30]
param rho   = 28 in [0, 60]
param beta  = 8/3

x' = sigma*(y - x)
y' = x*(rho - z) - y
z' = x*y - beta*z

init x = 1
init y = 1
init z = 1

run t in [0, 40] dt = 0.005
