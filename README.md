This project implements an Image Caption Generator that automatically describes the contents of an image using natural language. It combines the power of Convolutional Neural Networks (CNNs) and Recurrent Neural Networks (RNNs) to extract image features and generate descriptive captions.

The architecture involves two main components:

Image Feature Extraction: We use a pre-trained ResNet50 model (without its final classification layer) to extract high-level features from input images. These features summarize the visual content of the image in a compact form.

Caption Generation: An LSTM-based decoder takes the extracted image features along with previously generated words to predict the next word in the caption. The decoder is trained on a dataset of images and corresponding human-written captions.

To generate captions, the model supports two strategies:

Greedy Search: Selects the most probable word at each step.

Beam Search: Explores multiple candidate sequences to find the best caption based on overall probability.

The project is deployed using Streamlit, allowing users to upload an image and instantly view captions generated using both strategies. The application preprocesses the image, extracts its features, and displays the top captions in real-time.
