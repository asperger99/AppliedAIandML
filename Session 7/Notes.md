> Feedforward neural networks and back-propagation algorithm

- A linear classifier can not solve every classification problem as some datasets are not linearly separable

### Perceptron

- Perceptron is a single layer neural network
- Output produced by taking a linear combination of input features
- ![[Pasted image 20261128095922.png]]
	- Here output act as a step function or threshold like > 0 means class 1 else class 2
- Example:![[Pasted image 20261128100019.png]]

> **Perceptron can’t model nonlinear functions or decision boundaries**

### Multi-layer perceptron

- Multilayer perceptron is a supervised feed forward neural network
- It can handle non-linear functions or decision boundaries by using hidden layers and activation functions
- ![[Pasted image 20261128100710.png]]

##### Structure of MLP
- Input layer : set of nodes takes feature values for a sample
  no of nodes in this layer = dimension of data = no of features
- output layer : set of nodes that gives the class labels
  no of nodes in this layer = no of class labels in the training data
- Multiple hidden layers, each layer contains a set of nodes
  - if there is only one hidden layer , it is often called a shallow MLP
  - If there are many hidden layers, it is called a deep MLP
  - Higher the number of hidden layers, deeper the network

##### Ingredients of a Deep Network
These are things we need to know in order to describe a deep network
- Weight (strength of connection) from one node to the another node in the next layer
- Bias of each non-input node
- Activation function inside each non-input node.
  Eg: sigmoid function

**Example**
- ![[Pasted image 20261128115211.png]]
- ![[Pasted image 20261128115337.png]]
	- Here h is activation function whose output acts as input for perceptron of next layer
- ![[Pasted image 20261128115528.png]]
- ![[Pasted image 20261129095754.png]]
>Here one activation function is ReLU(Rectified Linear Unit) = max(0,x)
  and other function is sigmoid = 1/1+e^-z to get final output between 0 and 1
### Activation Functions

- In an MLP, an activation function is a nonlinear mathematical function applied to the weighted sum of inputs (plus bias) at each neuron.
- It determines the neuron's output.
  Neuron's output goes through activation function and its result is feeded as input to the next layer neurons
- It enables the network to learn complex, nonlinear relationships in data.
- Examples
	-  ReLU(Rectified Linear Unit) = max(0,x)
	- sigmoid = 1/1+e^-z to get final output between 0 and 1

> [!NOTE]
> Without nonlinear activation, a deep neural network is equivalent to a linear model no matter how many layers we use

**Importance of Activation Functions**
- The purpose of activation functions is to introduce non-linearities into the network
- ![[Pasted image 20261129100857.png]]

#### Non-Linear Activation Functions

##### sigmoid
- ![[Pasted image 20261129102142.png]]
- sigmoid = 1/1+e^-z
- output ranges between 0 and 1
- Used for binary image classifier in the output layer of MLP

##### Tanh
- Tanh (tan hyperbolic) activation function
- ![[Pasted image 20261129102313.png]]
- It gives Zero centered output (-1 to 1) unlike sigmoid (0 to 1)
- Keeps the next layer's inputs closer to zero mean, improving optimization and convergence.
- For sigmoid as well as tanh, gradients saturate i.e. gradients become close to zero as the function tends to its extreme values because slope is nearly flat for extreme values
	- Why This Matters in Neural Networks
		- **The Vanishing Gradient Problem:** During backpropagation, gradients are multiplied across layers via the chain rule. Because $\sigma'(x) \le 0.25$ everywhere (and $\tanh'(x) \le 1$, typically much smaller for $\vert{}x\vert{} > 2$), multiplying these small fractions across deep networks causes the gradient signal to decay exponentially toward zero before reaching earlier layers, halting weight updates.
    
		- **Dead/Stuck Neurons:** If weights are initialized too large or learning rates push pre-activations into the flat tails (e.g., $\vert{}x\vert{} > 4$ for sigmoid, $\vert{}x\vert{} > 3$ for $\tanh$), the local gradient becomes negligible, making it nearly impossible for gradient descent to recover those neurons.
		    
		- **Why $\tanh$ is still preferred over Sigmoid in hidden layers:** Even though both saturate, $\tanh$ is **zero-centered** (outputs in $(-1, 1)$) and has a steeper maximum derivative ($1.0$ vs. $0.25$), which prevents zig-zagging weight updates and slows down gradient decay compared to sigmoid. Modern architectures generally replace both in hidden layers with **ReLU** or **GELU** to avoid positive-side saturation altogether.

##### ReLU

- Rectified Linear Unit (ReLU) activation function
- ![[Pasted image 20261129103210.png]]
- Default activation function for many types of neural networks
	- Computationally efficient as it does a thresholding operation
	- It introduces sparsity in the network as only a fraction of neurons active at a time
	- It helps in backpropagation as its derivative is neither 0 or 1

##### Leaky ReLU
- ![[Pasted image 20261129103333.png]]
- Dying ReLU Problem
	- Neurons can sometimes become inactive and only output 0
	- This happens when large negative inputs result in zero gradient,
	  leading to neurons that never activate and cannot learn further
- Leaky ReLU avoids Dying ReLU problem by adding a small slope to negative side of ReLU
- ReLU and Leaky ReLU are among the most popular ones for hidden layers as activation function

##### SoftMax activation
- ![[Pasted image 20261129103515.png]]
- Used in the output layer of multi-class classification function
  Eg: classification of digits between 0,
  classify among different animals, etc

#### MLP Can Learn Any Nonlinear Function

![[Pasted image 20261129133626.png]]


**1. Limitation of a single neuron**

- A single sigmoid neuron produces one sigmoid-shaped curve.
- It cannot represent every type of nonlinear function by itself.
- By combining multiple hidden units, an MLP can create more complex functions and nonlinear decision boundaries.

**2. Combining two sigmoid functions**

Above slide demonstrates how two sigmoid functions can be combined to create a new function.

Hidden unit 1:

$$  
h_{n1}(x)=\sigma(x)  
$$

Hidden unit 2:

$$  
h_{n2}(x)=\sigma(x-5)  
$$

- $h_{n1}(x)$ transitions from 0 to 1 around $x=0$.
- $h_{n2}(x)$ transitions from 0 to 1 around $x=5$.
- Subtracting the second function from the first creates a region where the output is high only between the two transitions.

$$  
p(y=\text{red}\mid x)=h_{n1}(x)-h_{n2}(x)  
$$

$$  
p(y=\text{red}\mid x)=\sigma(x)-\sigma(x-5)  
$$

**3. Intuition behind the combination**

|**Input region**|**First sigmoid**|**Second sigmoid**|**Difference**|
|---|---|---|---|
|Before $x=0$|0|0|0|
|Between $x=0$ and $x=5$|1|0|1|
|After $x=5$|1|1|0|

The combination creates an approximately rectangular function.

The key idea is that two sigmoid functions, when combined appropriately, can create a function that neither sigmoid could produce individually.

**4. Role of weights**

The output of the hidden units is combined using weights:

$$  
\hat{y}=v_1h_{n1}(x)+v_2h_{n2}(x)  
$$

In the slide, one hidden unit contributes positively and the other negatively.

The weights control how the hidden functions are combined to produce the desired shape.

By learning suitable weights and biases, the MLP can:

- Shift sigmoid transitions to different input locations.
- Combine multiple sigmoid curves.
- Create more complex function shapes.

**5. Universal Approximation Theorem**

A single-hidden-layer MLP with a sufficiently large number of hidden units can approximate any function (Hornik, 1991).

This means that by combining enough nonlinear hidden units, an MLP can approximate complex nonlinear functions.

The number of hidden units determines how much flexibility the network has to represent different function shapes.

### Measuring Performance of a Neural Network

#### Loss Functions
- Loss function measures how well a machine learning model’s predicted outputs match the true labels
- The loss function is used to optimize the loss, which means that the model makes fewer mistakes on the training data.

#### Loss functions for regression problem

- We use **Mean Squared Error i.e. MSE** here
- 
$$  
    MSE = \frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2  
$$
- $y_i$ = Actual (true) target value of the $i^{th}$ data point.
- $\hat{y}_i$ = Predicted value of the $i^{th}$ data point.
- $n$ = Total number of data points.
- Lower MSE indicates better predictions.

#### Loss functions for classification problem
- We use **Binary Cross Entropy Loss**
- In binary classification, the model outputs a probability using the sigmoid activation, and Binary Cross Entropy measures how wrong that probability is relative to the actual label.
- 
$$  
L=-\frac{1}{N}\sum_{i=1}^{N}  
\left[  
y_i\log(\hat{y}_i)+(1-y_i)\log(1-\hat{y}_i)  
\right]  
$$
- In Binary Cross Entropy (BCE), the **log is the natural logarithm (ln)**, meaning its base is e $\approx$ 2.718.
	$\log(x)=\ln(x)$
- Understanding the graph of  $\ln(x)$

	- At x=1, $\ln(1)$=0.
	- At x=0.5, $\ln(0.5)\approx$-0.693.
	- At x=0.1, $\ln(0.1)\approx$-2.303.
	- At x$\rightarrow0^+, \ln(x)\rightarrow-\infty$
	- At x=10, $\ln(10)\approx2.303$

The important property for BCE is:

When the predicted probability approaches 0, its log approaches negative infinity.

Because BCE has a negative sign in front, the loss approaches positive infinity.


**The formula handles both possible actual labels.**
Case 1: Actual class is Spam ($y_i=1$)
The formula becomes:
$$  
L_i=-\log(\hat{y}_i)  
$$
***
Case 2: Actual class is Not Spam ($y_i=0$)
The formula becomes:

$$  
L_i=-\log(1-\hat{y}_i)  
$$

#### Loss Function for Classification Problem – Multi-class Classification

##### Multiclass Classification
- Unlike binary classification, where there are only two possible classes, multiclass classification involves predicting one class out of $K$ possible classes. Example: Animal Classification
	- Horse
	- Rabbit
	- Dog

- For an image of a horse, the expected output is:

$$  
y = [1,0,0]  
$$
	This is called One-Hot Encoding.
- For multiclass classification:
	- Number of output nodes = Number of classes ($K$).
	- Activation function = Softmax.

Each output node represents the probability of one class.
For example:

|**Class**|**Predicted Probability**|
|---|---|
|Horse|0.85|
|Rabbit|0.10|
|Dog|0.05|

Softmax ensures that:

$$  
\sum_{k=1}^{K}\hat{y}_{ik}=1  
$$

The probabilities of all classes add up to 1.
The predicted class is the one with the highest probability.

##### Categorical Cross Entropy (CCE) Loss

For multiclass classification, we use Categorical Cross Entropy Loss.

$$  
L=-\frac{1}{N}\sum_{i=1}^{N}\sum_{k=1}^{K}  
y_{ik}\log(\hat{y}_{ik})  
$$

Where:

- $N$ = Total number of data points.
- $K$ = Total number of classes.
- $y_{ik}$ = Actual one-hot encoded label for class $k$.
- $\hat{y}_{ik}$ = Predicted probability for class $k$.

#### Loss Function for Classification Problem – Multi-label Classification

##### Multi-label Classification

In multi-label classification, a single input can belong to multiple classes simultaneously.

Example: 
![[Pasted image 20261129141828.png]]
The given image contains:

- Cat → Present (1)
- Bird → Present (1)
- Horse → Absent (0)
- Dog → Absent (0)

Actual labels using multi-hot encoding:

$$  
y=[0,1,0,1]  
$$

Unlike multiclass classification, multiple labels can be 1 simultaneously.

**Output of the model**

For multi-label classification:

- Number of output nodes = Number of labels ($L$).
- Activation function = Sigmoid (independently for each output).

Each output node predicts the probability of its corresponding label being present.

Example:

|**Label**|**Actual**|**Predicted Probability**|
|---|---|---|
|Horse|0|0.10|
|Cat|1|0.90|
|Dog|0|0.20|
|Bird|1|0.85|

Unlike Softmax, Sigmoid does not require the output probabilities to add up to 1.

Each label is predicted independently.

##### Binary Cross Entropy Loss for Each Label

We use sum of Binary Cross Entropy for every label.
$$
L = -\frac{1}{N}\sum_{i=1}^{N}\sum_{k=1}^{L}
\left[
y_{ik}\log(\hat{y}_{ik}) +
(1-y_{ik})\log(1-\hat{y}_{ik})
\right]
$$

Where:

- $N$ = Number of data points.
- $L$ = Number of possible labels.
- $y_{ik}$ = Actual value of label $k$ for data point $i$ (0 or 1).
- $\hat{y}_{ik}$ = Predicted probability of label $k$.


### Designing a NN for real world problem

**Input Layer**
- Identify no of features
- No of input neurons = no of features

**Hidden Layers**
- Few layers for simple task
- Many layers for complex high dimensional data where we need to handly multi-degree polynomial boundaries

**Output Layer**
- One neuron for Binary Classification
	- Email spam/not spam
- No of neurons = no of classes for multi-class classification
	- Identify digit between 0 to 9
- No of neurons = no of labels for multi-label classification
	- Identify which animals are in image

| **Application**                                       | **Output Neurons** | **Activation (Output)** | **Loss Function**         |
| ----------------------------------------------------- | ------------------ | ----------------------- | ------------------------- |
| Handwritten Digit Recognition (MNIST)                 | 10 (digits 0–9)    | Softmax                 | Categorical Cross Entropy |
| Spam Email Detection                                  | 1                  | Sigmoid                 | Binary Cross Entropy      |
| Image Tagging (Cat/Dog/Cow/Horse)                     | 4 (one per animal) | Sigmoid                 | Binary Cross Entropy      |
| Stock Price Prediction                                | 1                  | Linear / Identity       | Mean Squared Error (MSE)  |
| Sentiment Analysis (Positive/Negative)                | 1                  | Sigmoid                 | Binary Cross Entropy      |
| Sentiment Analysis (Positive/Neutral/Negative)        | 3                  | Softmax                 | Categorical Cross Entropy |
| Disease Classification (Multiple Diseases)            | Number of classes  | Softmax                 | Categorical Cross Entropy |
| House Price Prediction                                | 1                  | Linear / Identity       | Mean Squared Error (MSE)  |
| Age Prediction                                        | 1                  | Linear / Identity       | Mean Squared Error (MSE)  |
| Image Classification (One class among N)              | N (one per class)  | Softmax                 | Categorical Cross Entropy |
| Multi-label Classification (Multiple labels possible) | N (one per label)  | Sigmoid                 | Binary Cross Entropy      |
| Sales Prediction                                      | 1                  | Linear / Identity       | Mean Squared Error (MSE)  |

### How do we get the weights and Biases?

#### Gradient Descent Algorithm

Gradient Descent is an **optimization algorithm used to minimize the loss function** by updating the model’s parameters (weights and biases)
![[Pasted image 20261129195950.png]]

**Algorithm**

1. Initialize weights and biases randomly.
2. Calculate predictions using the current weights.
3. Calculate the loss.
4. Calculate the gradient (derivative of loss with respect to weights).
5. Update weights in the direction opposite to the gradient.
6. Repeat until the loss converges or a stopping condition is met.

**Weight Update Formula**

$$  
w_{\text{new}}=w_{\text{old}}-\eta\frac{\partial L}{\partial w}  
$$
Where:

|**Symbol**|**Meaning**|
|---|---|
|$w$|Model weight/parameter|
|$L$|Loss function|
|$\frac{\partial L}{\partial w}$|Gradient (slope of loss with respect to weight)|
|$\eta$|Learning rate (step size)|
|$-$|Moves in the direction of decreasing loss|


For bias:

$$  
b_{\text{new}}=b_{\text{old}}-\eta\frac{\partial L}{\partial b}  
$$

#### Back-propagation: To Learn the weights

- ![[Pasted image 20261129201047.png]]
***
##### Back-propagation and Chain rule

**What is Back-propagation?**

- Back-propagation is the process of **calculating how much each weight contributes to the final error (loss)** by propagating the loss gradient backward through the neural network.
- It uses the **Chain Rule of Derivatives** to calculate gradients.
- Back-propagation calculates gradients, while Gradient Descent uses those gradients to update the weights.

**Chain Rule**

- When one function depends on another function, we can calculate the derivative of the overall function using the Chain Rule.

Suppose: $y=f_1(z)$ and $z=f_2(x)$ then $y=f_1(z(x))$

Since `y` depends on `z`, and `z` depends on `x`:
$$
\frac{\partial y}{\partial x} = 
\frac{\partial y}{\partial z}  
\times  
\frac{\partial z}{\partial x}  
$$

**Intuition**
If:
- Changing `x` affects `z`
- Changing `z` affects `y`
Then changing `x` indirectly affects `y`.

Therefore, we multiply the individual derivatives to calculate the total effect of `x` on `y`.

---

##### Neural Network Architecture in the Example

The example shows a neural network with:

- 3 input neurons
- 2 hidden neurons
- 1 output neuron

Each input connects to both hidden neurons, and both hidden neurons connect to the output neuron.

The network has two sets of weights:

- `W` → Input layer to hidden layer
- `v` → Hidden layer to output layer

##### Forward Propagation

First, the network makes a prediction.

**Hidden layer**

The inputs are multiplied by weights and passed through an activation function.

$$  
h_n=g(W^T x_n)  
$$

Where:

- $x_n$ = input vector
- $W$ = weights between input and hidden layer
- $g$ = activation function
- $h_n$ = hidden layer output

The hidden layer produces two outputs:

$$  
h_n=  
\begin{bmatrix}  
h_{n1}\  
h_{n2}  
\end{bmatrix}  
$$

**Output layer**

The hidden outputs are multiplied by the output weights:

$$  
y_n=o(v^T h_n)  
$$

Where:

- $v$ = weights between hidden and output layer
- $o$ = output activation function
- $y_n$ = final prediction

**Overall flow**

$$  
x \rightarrow h \rightarrow y \rightarrow L  
$$

The network calculates its prediction and then calculates the loss $L$.

---

##### Back-propagation – Moving Backward

Once we calculate the loss, we start calculating derivatives **from the last layer and move backward**.

Our goal is to calculate:

$$  
\frac{\partial L}{\partial w}  
$$

This tells us:

If I change a particular weight slightly, how much will the loss change?

**Step 1: Calculate gradient for output-layer weights**

- The output depends on hidden neurons, and hidden neurons depend on the input-layer weights.
- For an output weight $v_j$:

$$\frac{\partial L}{\partial v_j}=
\frac{\partial L}{\partial y}  
\times  
\frac{\partial y}{\partial v_j}  
$$

- We start from the loss and calculate the gradient of the output-layer weights.

**Step 2: Calculate gradient for hidden-layer weights**

- Hidden-layer weights affect the hidden neurons, which affect the output, which affects the loss.
- Therefore, we use the Chain Rule:

$$\frac{\partial L}{\partial w_{ij}}=

\frac{\partial L}{\partial h_j}  
\times  
\frac{\partial h_j}{\partial w_{ij}}  
$$

- But the hidden neuron affects the loss through the output neuron. So:
$$\frac{\partial L}{\partial h_j}=
\frac{\partial L}{\partial y}  
\times  
\frac{\partial y}{\partial h_j}  
$$

Combining them:
$$
\frac{\partial L}{\partial w_{ij}}=
\frac{\partial L}{\partial y}  
\times  
\frac{\partial y}{\partial h_j}  
\times  
\frac{\partial h_j}{\partial w_{ij}}  
$$

This is the Chain Rule applied across multiple layers.

---

##### Why Can We Reuse Calculations?

- Suppose the loss depends on hidden neuron $h_1$.
- All the weights connected to $h_1$ share the derivative:

$$  
\frac{\partial L}{\partial h_1}  
$$
- For example:
**
$$
\frac{\partial L}{\partial w_{11}}=
\frac{\partial L}{\partial h_1}  
\times  
\frac{\partial h_1}{\partial w_{11}}  
$$
$$
\frac{\partial L}{\partial w_{21}}=
\frac{\partial L}{\partial h_1}  
\times  
\frac{\partial h_1}{\partial w_{21}}  
$$
$$
\frac{\partial L}{\partial w_{31}}=
\frac{\partial L}{\partial h_1}  
\times  
\frac{\partial h_1}{\partial w_{31}}  
$$

- Notice that all three calculations reuse:
$$  
\frac{\partial L}{\partial h_1}  
$$

- We calculate this shared derivative once and reuse it.
  This makes backpropagation computationally efficient.
##### Back-propagation vs Gradient Descent

|**Backpropagation**|**Gradient Descent**|
|---|---|
|Calculates gradients|Updates weights|
|Uses Chain Rule|Uses learning rate and gradients|
|Determines how much each weight contributes to loss|Determines how weights should change|
|Works backward through the network|Moves weights toward lower loss|

**Together**

Back-propagation:

$$  
\text{Calculate gradients}  
$$

Gradient Descent:
$$
w{\text{new}} = w{\text{old}}-
\eta  
\frac{\partial L}{\partial w}  
$$


##### Overall Process

```text
           FORWARD PROPAGATION
                   ↓
            Input Data (x)
                   ↓
             Hidden Layer
                   ↓
             Output Layer
                   ↓
             Prediction (ŷ)
                   ↓
             Calculate Loss
                   ↓
           BACKPROPAGATION
                   ↓
       Calculate Output Gradients
                   ↓
       Calculate Hidden Gradients
                   ↓
          Calculate Weight Gradients
                   ↓
            GRADIENT DESCENT
                   ↓
             Update Weights
                   ↓
              Repeat
```
### Wide or Deep NN ?

- We can handle any level of high dimensional polynomial function using very wide single layer NN
- But we prefer Deep over wide NN
- Reason being how our own mind applies intelligence to perform any taks like classification, It does in multiple steps.
  Eg: we look to features like nose, eyes hair etc to identify any animal
  We apply same kind of workflow through Deep NN where each layer identifies some specific features
- ![[Pasted image 20261129204822.png]]

- Higher layers help learn more directly useful/interpretable features (also useful for compressing data using a small number of features)

#### Shallow Neural Network and Deep Neural Network

| **Aspect**          | **Shallow Neural Network**                            | **Deep Neural Network**                           |
| ------------------- | ----------------------------------------------------- | ------------------------------------------------- |
| Number of Layers    | One hidden layer between the input and output layers  | Multiple hidden layers                            |
| Handling Complexity | Good for simple or linearly separable problems        | Excellent at handling complex non-linear patterns |
| Applications        | Linear Regression, Simple Binary Classification, etc. | Image and Speech Recognition                      |
| Feature Learning    | Limited capability due to a smaller number of layers  | Capable of learning complex features              |
