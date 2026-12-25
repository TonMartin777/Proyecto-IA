import pickle

def guardarObjeto(objecte, nom: str = "save"):
    """ Recibe un objeto y lo guarda a un archivo pkl con el nombre establecido """
    with open(nom + ".pkl", 'wb') as outp:
        pickle.dump(objecte, outp, pickle.HIGHEST_PROTOCOL)

def recuperarObjeto(nom):
    """ Recibe un nombre de arxivo pkl i devuelve el objeto guardado en ese archivo. """
    if nom[-4:] != ".pkl":
        nom += ".pkl"
    with open(nom, 'rb') as inp:
        return pickle.load(inp)    