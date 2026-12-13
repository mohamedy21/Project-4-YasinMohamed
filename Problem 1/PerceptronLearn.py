

class PerceptronLearn:
  _learning = 1
  _epochs = 1
  _bias = 1
  _weights = None


  def __init__(self, learning:float, epochs:int):
    self.setLearning(learning)
    self.setEpochs(epochs)

  def train(self, data):
    pass


  def predict(self, data):
    pass


  def setLearning(self, learning):
    self._learning = learning

  def setEpochs(self, epochs):
    self._epochs = epochs

  def getLearning(self):
    return self._learning

  def getEpochs(self):
    return self._epochs


