import numpy as np
import pickle

class ANN():
    def __init__(self, NperL: list ):
        self.W = list()
        self.B = list()
        self.N = NperL
        self.alpha = 0.1
        self.alpha_reduct = 0.95
        self.createWnB()

    def createWnB(self):
        N = self.N
        self.W = []
        self.B = []
        for i in range(len(N)-1):  
            n_in = N[i]
            n_out = N[i+1]
            std = np.sqrt(2.0/n_in)
            w = np.random.randn(n_in, n_out).astype(np.float32) * std
            b = np.zeros(n_out).astype(np.float32)
            self.W.append(w)
            self.B.append(b)

    def feedForward(self, inputs: list):
        self.A = list()
        feed = np.array(inputs).astype(np.float32)
        self.A.append(feed)
        for i in range(len(self.W)):
            a = self.W[i].T@self.A[i] + self.B[i]
            if i < len(self.W)-1:
                a = np.maximum(a, 0)
            self.A.append(a)

    def _updateWnB(self, l: int, C: np.array):
        # its broadcasting, using this because simple transpose (.T) does not work with 1D array
        tempW = self.A[l-1][:, None]*C

        # --- CLIP GRADIENTS ---
        # If the gradient is 1000, force it down to 1. 
        # This stops the explosion immediately.
        tempW = np.clip(tempW, -1, 1)
        C_clipped = np.clip(C, -1, 1)
          
        self.W[l-1] -= self.alpha*tempW
        self.B[l-1] -= self.alpha*C

    def _updateC(self, l: int, C: np.array):
        newC = self.W[l-1]@C
        # print(newC)
        return newC

    def backPropagation(self, outputs: list):
        C = list()
        for i in range(len(self.A[-1])):
            C.append((self.A[-1][i] - outputs[i])) # this is for (deltaC/deltaA)*(deltaA/deltaZ) (2*(a-y)*1) but we remove 2
        C = np.array(C).astype(np.float32)
        nextC = self._updateC(len(self.A)-1, C)
        self._updateWnB(len(self.A)-1, C)
        for l in range(len(self.A)-2, 0, -1):
            delta_z = (self.A[l] > 0).astype(np.float32)
            C = nextC*delta_z
            nextC = self._updateC(l, C)
            self._updateWnB(l, C)

    def fit(self, inputs:list, outputs:list, alpha:float=0.1, alpha_reduct:float=0.95,  epochs:int=10, log:int=10):
        self.alpha = alpha
        self.alpha_reduct = alpha_reduct

        info_list = max(1, epochs//log)
        index = np.arange(len(inputs)) # for shuffling
        epoch_no = 1

        try:
            for epoch in range(epochs):
                if epoch > 0 and epoch % 2 == 0:
                    self.alpha *= self.alpha_reduct
                np.random.shuffle(index)
                total_error = 0
                for i in index:
                    self.feedForward(inputs[i])
                    self.backPropagation(outputs[i])

                    total_error += np.mean(((self.A[-1])-outputs[i])**2)
                if epoch%info_list == 0:
                    print(f"{epoch_no}. Epoch: {epoch+1}/{epochs} - Loss: {total_error/len(inputs):.5f}")
                    epoch_no += 1
            return True

        except KeyboardInterrupt:
            print("[!] Training Interrupted....")
            self.save_model("model_interrupt.pkl")
            return False

    def predict(self, inputs: list):
        self.feedForward(inputs)
        return self.A[-1]

    def predict_h(self, inputs: list):
        self.feedForward(inputs)
        result = list(self.A[-1])
        sorted_indices = [i for i, _ in sorted(enumerate(result), key=lambda x: x[1])]
        # print(sorted_indices)
        for i in sorted_indices:
            print(f"({i}) {result[i]:.4f}")
        return sorted_indices[::-1]

    def save_model(self, location: str):
        model_data = {
            "weights": self.W,
            "biases": self.B,
            "neurons/layer": self.N,
            "Learning_rate_a": self.alpha
        }
        with open(location, "wb") as f:
            pickle.dump(model_data, f)
        print(f"Model saved to {location}")

    def load(self, location: str):
        with open(location, "rb") as f:
            model_data = pickle.load(f)
            self.W = model_data['weights']
            self.B = model_data['biases']
            self.N = model_data['neurons/layer']
            print(f"Learning Rate (alpha): {model_data['Learning_rate_a']}")
            print(f"Neurons per Layer (N): {model_data['neurons/layer']}")
        print(f"Model loaded from {location}")

    def save_npz(self, location: str):
        arrays = {}

        # store weights
        for i, W in enumerate(self.W):
            arrays[f"W_{i}"] = np.asarray(W, dtype=np.float32)

        # store biases
        for i, B in enumerate(self.B):
            arrays[f"B_{i}"] = np.asarray(B, dtype=np.float32)

        arrays["NperL"] = np.asarray(self.N, dtype=np.int32)
        arrays["alpha"] = np.asarray(self.alpha, dtype=np.float32)

        np.savez(location, **arrays)
        print(f"Model saved to {location}")

    

    def load_npz(self, location: str):
        data = np.load(location, allow_pickle=False)

        W = []
        i = 0
        while f"W_{i}" in data:
            W.append(data[f"W_{i}"])
            i += 1

        B = []
        i = 0
        while f"B_{i}" in data:
            B.append(data[f"B_{i}"])
            i += 1

        N = data["NperL"]
        alpha = data["alpha"]

        self.W = W
        self.B = B
        self.N = N
        self.alpha = alpha
        print(f"Learning Rate (alpha): {alpha}")
        print(f"Neurons per Layer (N): {N}")
        
        return True
        
    def test(self, test_input: list, test_output: list):
        error = 0
        for i in range(len(test_input)):
            self.feedForward(test_input[i])
            error += np.mean((self.A[-1]-test_output[i])**2)
        return error/len(test_input)
