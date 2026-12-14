

"""
Class PerceptronLearn
    This class does the training and prediction of a network using the algorithm taught in class
"""

class PerceptronLearn:
  _learning = 1
  _epochs = 1
  _bias = 1
  _weights = None

  def __init__(self, learning:float, epochs:int):
    self.setLearning(learning)
    self.setEpochs(epochs)

  '''
  def train(self, data:list) -> None
    This function does the training for the perceptron. For each epoch, it takes in a data lists and first creates a weight vector of all ones.
    from there it separates the expected value from the list and attaches the bias term at the end. Then it calculates the hypothesis output
    based on the current weights and compares it to the expected output. If it matches the training continues until it goes through every row of data
    and gets the correct output. If it isn't correct is then updates the weights via the perceptron algorithm taught in class.
    Algorithm: (w[i] = w[i] + learningRate(expected - predicted) * x[i])
    If the max epochs is reached the training stops. Lastly the function calculates the training accuracy by using the current
    data and weights to predict the outputs. 
    
    Args:
      data: List that includes the features and the expected output
      
    Returns: None
  '''

  def train(self, data:list) -> None:
    feature_length = len(data[0])
    self._weights = [1] * feature_length

    for epoch in range(self.getEpochs()):
      converged = True
      for row in data:
        inputs = row[:-1]
        inputs.append(self._bias)
        expected_output = row[-1]

        output = 0
        for i in range(feature_length):
          output += self._weights[i] * inputs[i]

        if output > 0:
          prediction = 1.0
        else:
          prediction = 0.0

        if prediction != expected_output:
            converged = False

            for i in range(feature_length):
              self._weights[i] = (self._weights[i] + (self.getLearning() * (expected_output - prediction) * inputs[i]))

      if converged:
        print(f"The data converged after {epoch+1} epochs")
        break

      if epoch+1 == self.getEpochs():
        print(f"Max Epochs reached, data did not converge")

    correct = 0
    predicted_results = self.predict(data)

    for i in range(len(data)):
      expected = data[i][-1]
      prediction = predicted_results[i][1]

      if prediction == expected:
        correct += 1

    acc = (correct / len(data)) * 100
    print(f"Training accuracy: {acc}%")
    print(f"Weights found: {self._weights}")


  '''
  def predict(data:list) -> int
    This function takes in the data and returns a predicted output based on the weights found during training. First it separates
    the features and output and then adds the bias term on to the end. From there it finds the output and then attaches it 
    to the input and returns a list.
     
    Args:
      data: list of the data that is used to predict outputs
      
    Returns: list with both the input data and prediction value
  '''

  def predict(self, data:list) -> list:

    results = []

    for row in data:
      input_data = row[:-1]
      input_data.append(self._bias)

      output = 0
      for i in  range(len(self._weights)):
        output += self._weights[i] * input_data[i]

      prediction = 0
      if output > 0:
        prediction = 1

      results.append((input_data, prediction))
    return results



  ''' Just some getters and setters for learning rate and epochs '''

  def setLearning(self, learning:float):
    self._learning = learning

  def setEpochs(self, epochs:int):
    self._epochs = epochs

  def getLearning(self) -> float:
    return self._learning

  def getEpochs(self) -> float:
    return self._epochs




