# Predator-prey model. x = prey, y = predators.
# Conserved quantity: V = delta*x - gamma*log(x) + beta*y - alpha*log(y)
param alpha = 1.5
param beta  = 1
param gamma = 3
param delta = 1

x' = alpha*x - beta*x*y
y' = delta*x*y - gamma*y

init x = 10
init y = 5

run t in [0, 20] dt = 0.01
