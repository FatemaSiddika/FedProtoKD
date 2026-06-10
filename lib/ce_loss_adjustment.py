import matplotlib.pyplot as plt
import numpy as np
import torch


def sigmoid_scaling(normalized_distance, central_point, increase_factor=1.1):
    """
    A scaling function to smoothly adjust the loss for the last 30%.
    The central point is dynamic, based on the distribution of distances.
    The increase_factor allows adjusting the scaling to ensure the total sum is larger.
    """
    return increase_factor * (1 - 1 / (1 + torch.exp(-10 * (normalized_distance - central_point))))  # Sigmoid scaling

def maximize_and_adaptively_reduce_loss(filtered_data, ce_loss, gamma=0.7):

    total_samples = len(filtered_data)
    num_positive = int(total_samples * gamma)

    # Extract the distances from the filtered data
    distances = np.array([x[1] for x in filtered_data])

    # Compute inverse of distances (1/distance) for giving higher importance to smaller distances
    inverse_distances = 1 / (distances + 1e-8)  # Add epsilon to avoid division by zero

    # Normalize the inverse distances between 0 and 1
    min_inv_distance, max_inv_distance = inverse_distances.min(), inverse_distances.max()
    normalized_inverse_distances = (inverse_distances - min_inv_distance) / (max_inv_distance - min_inv_distance)

    # Use the median of the normalized distances as the central point for sigmoid scaling
    central_point = np.median(normalized_inverse_distances)

    # Adjust the CE loss based on the normalized inverse distances
    adjusted_ce_loss = torch.zeros(total_samples)
    factor_list = []
    normalized_distance_list = []

    for idx, (original_index, distance, image, label) in enumerate(filtered_data):
        normalized_distance = normalized_inverse_distances[idx]
        normalized_distance_list.append(normalized_distance)

        if idx < num_positive:
            # Maximize loss for the top 70% (closer distances): Apply inverse normalized distance
            factor = 1 + normalized_distance  # Increase the importance of smaller distances
            adjusted_ce_loss[idx] = ce_loss[idx] * factor
            factor_list.append(factor)
        else:
            # For the last 30%, use a smooth sigmoid-based reduction factor centered on the median
            factor = sigmoid_scaling(torch.tensor(normalized_distance), central_point, increase_factor=1)  # Less aggressive reduction
            adjusted_ce_loss[idx] = ce_loss[idx] * factor
            factor_list.append(factor.item())

    # Calculate the mean of the adjusted CE loss
    mean_adjusted_loss = adjusted_ce_loss.mean()
    print(f'mean_adjusted_loss: {mean_adjusted_loss:.7f}')
    print(f'adjusted_ce_loss: {[f"{x:.7f}" for x in adjusted_ce_loss]}')

    # Return adjusted CE loss
    return adjusted_ce_loss

# Example filtered_data (assuming it's already sorted based on the distance)
# Generate 100 random samples for filtered_data
# np.random.seed(42)  # For reproducibility
num_samples = 100
filtered_data = [
    (i, np.random.uniform(0.05, 100.0), np.random.rand(28, 28), np.random.randint(0, 10)) for i in range(num_samples)
]

# Generate 100 random Cross-Entropy loss values
ce_loss = torch.tensor(np.random.uniform(0.1, 1.0, size=num_samples))

print("Original CE Loss:", [f"{x:.7f}" for x in ce_loss])
# Apply dynamic adjustment to the CE loss to maximize top 70% and adaptively reduce the last 30%
adjusted_ce_loss = maximize_and_adaptively_reduce_loss(
    filtered_data, ce_loss, gamma=0.8
)

print("Adjusted CE Loss:", [f"{x:.7f}" for x in adjusted_ce_loss])
print(f"Sum of Adjusted CE Loss: {adjusted_ce_loss.sum().item():.7f}")
print(f"Mean of Adjusted CE Loss: {adjusted_ce_loss.mean().item():.7f}")
# Print results
print(f"Sum of Original CE Loss: {ce_loss.sum().item():.7f}")
print(f"Mean of Original CE Loss: {ce_loss.mean().item():.7f}")


# Convert to numpy for plotting
ce_loss_np = ce_loss.numpy()
adjusted_ce_loss_np = adjusted_ce_loss.numpy()

# Plotting the Original CE Loss and Adjusted CE Loss
plt.figure(figsize=(25, 12))
plt.plot(range(num_samples), ce_loss_np, label="Original CE Loss", marker='o', linestyle='-', markersize=4)
plt.plot(range(num_samples), adjusted_ce_loss_np, label="Adjusted CE Loss", marker='x', linestyle='--', markersize=4)

plt.title("Original CE Loss vs Adjusted CE Loss")
plt.xlabel("Sample Index")
plt.ylabel("Loss Value")
plt.legend()
plt.grid(True)
# plt.show()
plt.savefig(f'loss_adjust.png')
