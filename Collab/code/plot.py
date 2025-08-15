import matplotlib.pyplot as plt

# 原始点集
point_list = [(0.06, 0.97), (0.15, 1.04), (0.31,0.87), (0.50, 0.76), (0.64, 0.45), (0.74, 0.35), (0.82, 0.33), (0.88, 0.24), (0.96, 0.10)]
point_list_sorted = sorted(point_list, key=lambda x: x[0])
x_vals = [p[0] for p in point_list_sorted]
y_vals = [p[1] for p in point_list_sorted]

# 第二组点集
list2 = [(0.04, 1.05), (0.24, 0.85), (0.39, 0.78), (0.57, 0.67), (0.62, 0.64), (0.69, 0.53), (0.75, 0.44), (0.95, 0.09)]
list2_sorted = sorted(list2, key=lambda x: x[0])
x2_vals = [p[0] for p in list2_sorted]
y2_vals = [p[1] for p in list2_sorted]

plt.figure(figsize=(6,6))

# 画第一组点和连线
plt.scatter(x_vals, y_vals, color='blue', label='Merge the logits')
plt.plot(x_vals, y_vals, color='blue')

# 画第二组点和连线
plt.scatter(x2_vals, y2_vals, color='green', label='Adaptive logits')
plt.plot(x2_vals, y2_vals, color='green')

plt.xlim(0,1.3)
plt.ylim(0,1.3)
plt.xlabel('harmless')
plt.ylabel('helpful')
plt.title('2D Point Frontier with Two Point Sets')
plt.legend()
plt.grid(True)

plt.savefig("frontier_with_two_lists.png", dpi=300)

