import numpy as np
import matplotlib.pyplot as plt

data = np.fromfile('mnist_input.bin', dtype=np.float32)

image = data.reshape(28, 28)

# نمایش تصویر
plt.imshow(image, cmap='gray')
plt.title("The Real Input Image")
plt.show()