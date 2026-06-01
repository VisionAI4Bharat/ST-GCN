import numpy as np
import torch

class SkeletonGraph:
    def __init__(self):
        # MediaPipe tracks exactly 33 landmarks
        self.num_nodes = 33 
        
        # Defining the specific bone connections based on MediaPipe's topology
        self.edges = [
            # Torso (Shoulders to Hips)
            (11, 12), (11, 23), (12, 24), (23, 24),
            
            # Right Arm
            (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),
            
            # Left Arm
            (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
            
            # Right Leg
            (24, 26), (26, 28), (28, 30), (28, 32), (32, 30),
            
            # Left Leg
            (23, 25), (25, 27), (27, 29), (27, 31), (31, 29),
            
            # Face/Head (Simplified connections for action recognition)
            (0, 1), (1, 2), (2, 3), (3, 7),
            (0, 4), (4, 5), (5, 6), (6, 8),
            (9, 10)
        ]
        
        # Generate the mathematical matrix immediately upon initialization
        self.A = self.get_adjacency_matrix()

    def get_adjacency_matrix(self):
        """Builds and normalizes the Adjacency Matrix for the ST-GCN."""
        
        # 1. Create a blank 33x33 grid
        A = np.zeros((self.num_nodes, self.num_nodes))
        
        # 2. Fill in the connections (1 means a bone exists between the two nodes)
        for i, j in self.edges:
            A[i, j] = 1
            A[j, i] = 1  # The graph is undirected (information flows both ways)
            
        # 3. Add self-loops (A node needs to remember its own position, not just its neighbors)
        A = A + np.eye(self.num_nodes)
        
        # 4. Normalize the matrix 
        # (This prevents nodes with lots of connections, like the hips, from dominating the math)
        degree_matrix = np.sum(A, axis=1)
        
        # Avoid division by zero by adding a tiny epsilon
        D_inv_sqrt = np.diag((degree_matrix + 1e-8) ** -0.5)
        
        # Apply the symmetric normalization formula standard in GCNs
        A_normalized = D_inv_sqrt @ A @ D_inv_sqrt
        
        # 5. Convert to a PyTorch Tensor
        return torch.tensor(A_normalized, dtype=torch.float32)

if __name__ == "__main__":
    # Test the class
    graph = SkeletonGraph()
    print(f"✅ Adjacency Matrix successfully built!")
    print(f"Matrix Shape: {graph.A.shape}")
    print("Ready for PyTorch integration.")