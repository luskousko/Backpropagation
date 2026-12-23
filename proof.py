import math

# Vstupy podla tabulky pridelenia: Kacmarova Lucia, Bc.
x = [0.40, 0.20, 0.90, 0.10]
W = [
    [-0.80,  0.20, 0.40,  0.50],  # w11, w12, w13, w14
    [-0.80, -0.50, 0.60, -0.10]   # w21, w22, w23, w24
]
b = [-0.13, -0.10]
v = [0.70, -0.70]
c = 0.02
alpha = 0.06
y = 0.9


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))


def forward_pass(x, W, b, v, c, y):
    z = [sum(W[j][i] * x[i] for i in range(4)) + b[j] for j in range(2)]
    h = [sigmoid(z[j]) for j in range(2)]
    y_hat = v[0] * h[0] + v[1] * h[1] + c
    loss = 0.5 * (y - y_hat) ** 2
    return z, h, y_hat, loss


tab1_rows = []
tab2_rows = []
tab3_rows = []

for epoch in [1, 2]:
    z, h, y_hat, loss = forward_pass(x, W, b, v, c, y)

    delta = y_hat - y
    dL_dv = [delta * h[j] for j in range(2)]
    dL_dc = delta

    delta_h = [delta * v[j] * h[j] * (1.0 - h[j]) for j in range(2)]

    dL_dW = [[delta_h[j] * x[i] for i in range(4)] for j in range(2)]
    dL_db = [delta_h[j] for j in range(2)]

    tab1_rows.append((f"{epoch}.", z[0], z[1], h[0], h[1], y_hat, loss, delta, delta_h[0], delta_h[1]))

    w1_grad_str = ", ".join(f"{g:.6f}" for g in dL_dW[0])
    w2_grad_str = ", ".join(f"{g:.6f}" for g in dL_dW[1])
    print(f"--- Epoch {epoch} ---")
    print(f"z1 = {z[0]:.6f}, z2 = {z[1]:.6f}")
    print(f"h1 = {h[0]:.6f}, h2 = {h[1]:.6f}")
    print(f"y_hat = {y_hat:.6f}, loss = {loss:.6f}")
    print(f"delta = {delta:.6f}, delta_1 = {delta_h[0]:.6f}, delta_2 = {delta_h[1]:.6f}")
    print(f"dL/dv1 = {dL_dv[0]:.6f}, dL/dv2 = {dL_dv[1]:.6f}, dL/dc = {dL_dc:.6f}")
    print(f"dL/dW1 = [{w1_grad_str}], dL/db1 = {dL_db[0]:.6f}")
    print(f"dL/dW2 = [{w2_grad_str}], dL/db2 = {dL_db[1]:.6f}\n")

    for j in range(2):
        for i in range(4):
            W[j][i] -= alpha * dL_dW[j][i]
        b[j] -= alpha * dL_db[j]
        v[j] -= alpha * dL_dv[j]
    c -= alpha * dL_dc

    tab2_rows.append((f"{epoch}.", "h1", W[0][0], W[0][1], W[0][2], W[0][3], b[0]))
    tab2_rows.append(("",           "h2", W[1][0], W[1][1], W[1][2], W[1][3], b[1]))
    tab3_rows.append((f"{epoch}.", v[0], v[1], c))

z_k, h_k, y_hat_k, loss_k = forward_pass(x, W, b, v, c, y)
tab1_rows.append(("Check", z_k[0], z_k[1], h_k[0], h_k[1], y_hat_k, loss_k, None, None, None))

print("Table 1: Forward a backward propagation")
print(f"{'Epoch':<9} | {'z1':>9} | {'z2':>9} | {'h1':>9} | {'h2':>9} | {'y_hat':>9} | {'L':>9} | {'delta':>9} | {'delta1':>9} | {'delta2':>9}")
print("-" * 115)
for r in tab1_rows:
    d_str  = f"{r[7]:9.6f}" if r[7] is not None else f"{'-':>9}"
    d1_str = f"{r[8]:9.6f}" if r[8] is not None else f"{'-':>9}"
    d2_str = f"{r[9]:9.6f}" if r[9] is not None else f"{'-':>9}"
    print(f"{r[0]:<9} | {r[1]:9.6f} | {r[2]:9.6f} | {r[3]:9.6f} | {r[4]:9.6f} | {r[5]:9.6f} | {r[6]:9.6f} | {d_str} | {d1_str} | {d2_str}")

print("\nTable 2: Hidden layer parameters after update")
print(f"{'Epoch':<7} | {'Neuron':<6} | {'wj1':>10} | {'wj2':>10} | {'wj3':>10} | {'wj4':>10} | {'bj':>10}")
print("-" * 78)
for r in tab2_rows:
    print(f"{r[0]:<7} | {r[1]:<6} | {r[2]:10.6f} | {r[3]:10.6f} | {r[4]:10.6f} | {r[5]:10.6f} | {r[6]:10.6f}")

print("\nTable 3: Output layer parameters after update")
print(f"{'Epoch':<7} | {'v1':>10} | {'v2':>10} | {'c':>10}")
print("-" * 46)
for r in tab3_rows:
    print(f"{r[0]:<7} | {r[1]:10.6f} | {r[2]:10.6f} | {r[3]:10.6f}")

assert loss_k < tab1_rows[0][6], "Error: loss1 > loss2"
print(f"\nCheck: L_check ({loss_k:.6f}) < L_epoch1 ({tab1_rows[0][6]:.6f})")
