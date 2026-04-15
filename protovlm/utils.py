import matplotlib.pyplot as plt

# Persistent history during script execution
_loss_history = []

def save_loss_plot(current_loss, filename="training_loss.png"):
    """
    Receives a single loss value, adds it to the history, and updates the plot.
    """
    _loss_history.append(current_loss)
    
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, len(_loss_history) + 1), _loss_history, marker='o', linestyle='-', color='b')
    plt.title("Training Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)
    
    # Add numerical value to the last point for easier reading
    plt.annotate(f'{current_loss:.4f}', 
                 (len(_loss_history), current_loss),
                 textcoords="offset points", 
                 xytext=(0,10), 
                 ha='center')
    
    plt.savefig(filename)
    plt.close()
    print(f"Plot successfully updated at: {filename}")
