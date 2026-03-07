
import matplotlib.pyplot as plt
import numpy as np
import random
from scipy.optimize import fsolve

angle1 = 2*np.pi*random.random()
angle2 = 2*np.pi*random.random()
angle3 = 2*np.pi*random.random()
angle4 = 2*np.pi*random.random()
angle5 = 2*np.pi*random.random()

scale1 = random.random()
scale2 = random.random()
scale3 = random.random()
scale4 = random.random()
scale5 = random.random()


scales = [scale1, scale2, scale3, scale4, scale5]

translation1 = np.array([random.random(), random.random()])
translation2 = np.array([random.random(), random.random()])
translation3 = np.array([random.random(), random.random()])
translation4 = np.array([random.random(), random.random()])
translation5 = np.array([random.random(), random.random()])

matrix1 = scale1 * np.array([[np.cos(angle1), -np.sin(angle1)], 
                             [np.sin(angle1), np.cos(angle1)]])

matrix2 = scale2 * np.array([[np.cos(angle2), -np.sin(angle2)], 
                             [np.sin(angle2), np.cos(angle2)]])

matrix3 = scale3 * np.array([[np.cos(angle3), -np.sin(angle3)], 
                             [np.sin(angle3), np.cos(angle3)]])

matrix4 = scale4 * np.array([[np.cos(angle4), -np.sin(angle4)], 
                             [np.sin(angle4), np.cos(angle4)]])

matrix5 = scale5 * np.array([[np.cos(angle5), -np.sin(angle5)], 
                             [np.sin(angle5), np.cos(angle5)]])

transformations = [
    (matrix1, translation1, 0.0),
    (matrix2, translation2, 0.25),
    (matrix3, translation3, 0.5),
    (matrix4, translation4, 0.75),
    (matrix5, translation5, 1.0)
]

def apply_transform(point, matrix, translation):
    point_array = np.array(point)
    new_point = matrix @ point_array + translation
    return new_point.tolist()

points = [[0.5, 0.5, 0.5, 1]]

num_iterations = 10

for iteration in range(num_iterations):
    new_points = []
    
    for point in points:
        x, y, cumulative_color, count = point
        
        for matrix, translation, color_value in transformations:
            new_point = apply_transform([x, y], matrix, translation)
            new_cumulative = cumulative_color + color_value
            new_count = count + 1
            
            new_points.append([new_point[0], new_point[1], new_cumulative, new_count])
    
    points = new_points

points_x = [p[0] for p in points]
points_y = [p[1] for p in points]
colors = [p[2] / p[3] for p in points]

def box_counting_dim(points_x, points_y, num_sizes=15):
    
    points = np.array(list(zip(points_x, points_y)))
    
    x_range = np.ptp(points_x)
    y_range = np.ptp(points_y)
    data_range = max(x_range, y_range)
    
    max_box_size = data_range / 2
    min_box_size = data_range / 100
    
    box_sizes = np.logspace(np.log10(min_box_size), np.log10(max_box_size), num_sizes)
    
    counts = []
    
    for box_size in box_sizes:
        
        x_min, x_max = np.min(points_x), np.max(points_x)
        y_min, y_max = np.min(points_y), np.max(points_y)
        
        occupied_boxes = set()
        
        for x, y in points:
            
            box_x = int((x - x_min) / box_size)
            box_y = int((y - y_min) / box_size)
            occupied_boxes.add((box_x, box_y))
            
        counts.append(len(occupied_boxes))
        
    counts = np.array(counts)
    
    coeffs = np.polyfit(np.log(box_sizes), np.log(counts), 1)
    dimension = -coeffs[0]
    
    return dimension

def calculate_similarity_dimension(scales):
    
    def equation(D):
        
        return sum(s**D for s in scales) - 1
    
    initial_guess = 1.5
    
    D = fsolve(equation, initial_guess)[0]
    
    return D

plt.style.use('dark_background')
plt.figure(figsize=(10, 10))
plt.title(f"""Random Fractal
          Approximated Hausdorf Dimension: {box_counting_dim(points_x, points_y, num_sizes=15)}
          Approximated Self-Similar Dimension: {calculate_similarity_dimension(scales)}""")
plt.scatter(points_x, points_y, c=colors, s=0.5,
            cmap='winter', alpha=0.8, vmin=0, vmax=1)
plt.axis('equal')
plt.show()
