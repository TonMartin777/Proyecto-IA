class Infiltrado:
    def __init__(self, x, y):
        self.start = (x,y)
        self.pos = (x,y)
        self.tiene_objetivo = False
        self.capturado = False

    def reset(self):
        self.pos = self.start
        self.tiene_objetivo = False
        self.capturado = False

    
