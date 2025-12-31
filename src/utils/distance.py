# import math

# def get_centroid(box):
#     x1, y1, x2, y2 = box
#     cx = int((x1 + x2) / 2)
#     cy = int((y1 + y2) / 2)
#     return (cx, cy)

# def euclidean_distance(p1, p2):
#     return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)

# def find_violations(boxes, min_distance=75):
#     centroids = [get_centroid(box) for box in boxes]
#     violations = set()

#     for i in range(len(centroids)):
#         for j in range(i + 1, len(centroids)):
#             if euclidean_distance(centroids[i], centroids[j]) < min_distance:
#                 violations.add(i)
#                 violations.add(j)

#     return violations
import math

def get_centroid(box):
    x1, y1, x2, y2 = box
    cx = int((x1 + x2) / 2)
    cy = int((y1 + y2) / 2)
    return (cx, cy)

def euclidean_distance(p1, p2):
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)

def find_violations(boxes, min_distance=75, return_distances=False):
    centroids = [get_centroid(box) for box in boxes]
    violations = set()
    violating_pairs = []

    all_distances = [[] for _ in centroids]  # List of lists

    for i in range(len(centroids)):
        for j in range(i + 1, len(centroids)):
            dist = euclidean_distance(centroids[i], centroids[j])

            # Log distances for both i and j
            all_distances[i].append(dist)
            all_distances[j].append(dist)

            if dist < min_distance:
                violations.add(i)
                violations.add(j)
                violating_pairs.append((i, j))

    if return_distances:
        return violations, centroids, violating_pairs, all_distances
    else:
        return violations, centroids, violating_pairs
    
def track_nearest_neighbors(centroids):
    neighbor_info = {}
    for i, c1 in enumerate(centroids):
        distances = []
        for j, c2 in enumerate(centroids):
            if i == j:
                continue
            dist = euclidean_distance(c1, c2)
            distances.append((j, dist))
        nearest = sorted(distances, key=lambda x: x[1])[:3]
        neighbor_info[i] = nearest
    return neighbor_info
