# Task Word2Vec
This is a simple implementation of the Word2Vec algorithm using skip-gram with negative sampling.

Requirements:
- Python 3.x
- NumPy :)

To run the code, simply execute the `main.py` file. 
The model will be trained on first two chapters of "Little Prince" and will print similarity score between "little" and "prince" after training. 

Here is example log output:
```
Epoch 1/10, Loss: 3487.000814371931
Epoch 2/10, Loss: 3299.934653371596
Epoch 3/10, Loss: 3019.9562336446047
Epoch 4/10, Loss: 2771.054893335334
Epoch 5/10, Loss: 2574.6026669104644
Epoch 6/10, Loss: 2412.0556643526643
Epoch 7/10, Loss: 2281.2723881999063
Epoch 8/10, Loss: 2169.0096969350093
Epoch 9/10, Loss: 2066.843786703646
Epoch 10/10, Loss: 1974.5643685995278
similarity between 'draw' and 'me': 0.5898210409696927
```