import numpy as np 
from scipy.sparse import issparse
from scipy.sparse.linalg import svds
from interfaces import LossFunction, LossFunctionClosedFormMixin, LinearRegressionInterface, AbstractOptimizer
from descents import AnalyticSolutionOptimizer
from typing import Dict, Type, Optional, Callable
from abc import abstractmethod, ABC



class MSELoss(LossFunction, LossFunctionClosedFormMixin):

    def __init__(self, analytic_solution_func: Callable[[np.ndarray, np.ndarray], np.ndarray] = None):

        if analytic_solution_func is None:
            self.analytic_solution_func = self._plain_analytic_solution
        else:
            self.analytic_solution_func = analytic_solution_func

        

    def loss(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
        """
        X: np.ndarray, матрица регрессоров 
        y: np.ndarray, вектор таргета
        w: np.ndarray, вектор весов

        returns: float, значение MSE на данных X,y для весов w
        """
        residual = X @ w - y
        return np.mean(residual ** 2, axis=-1)
        # TODO: implement

    def gradient(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
        """
        X: np.ndarray, матрица регрессоров 
        y: np.ndarray, вектор таргета
        w: np.ndarray, вектор весов

        returns: np.ndarray, численный градиент MSE в точке w
        """
        residual = X @ w - y
        if issparse(X) or X.ndim == 2:
            return 2 * np.asarray(X.T @ residual).reshape(-1) / X.shape[-2]
        return 2 * np.einsum("...nd,...n->...d", X, residual) / X.shape[-2]
        # TODO: implement

    def analytic_solution(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Возвращает решение по явной формуле (closed-form solution)

        X: np.ndarray, матрица регрессоров 
        y: np.ndarray, вектор таргета

        returns: np.ndarray, оптимальный по MSE вектор весов, вычисленный при помощи аналитического решения для данных X, y
        """
        # Функция-диспатчер в одну из истинных функций для вычисления решения по явной формуле (closed-form)
        # Необходима в связи c наличием интерфейса analytic_solution у любого лосса; 
        # self-injection даёт возможность выбирать, какое именно closed-form решение использовать
        return self.analytic_solution_func(X, y)
        
    
    @classmethod
    def _plain_analytic_solution(cls, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        X: np.ndarray, матрица регрессоров 
        y: np.ndarray, вектор таргета

        returns: np.ndarray, вектор весов, вычисленный при помощи классического аналитического решения
        """
        matrix = X.toarray() if issparse(X) else np.asarray(X, dtype=float)
        gram = matrix.T @ matrix
        if np.linalg.matrix_rank(matrix) < matrix.shape[1]:
            return np.linalg.lstsq(matrix, y, rcond=None)[0]
        try:
            return np.linalg.solve(gram, matrix.T @ y)
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(matrix, y, rcond=None)[0]
    
    @classmethod
    def _svd_analytic_solution(cls, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        X: np.ndarray, матрица регрессоров 
        y: np.ndarray, вектор таргета

        returns: np.ndarray, вектор весов, вычисленный при помощи аналитического решения на SVD
        """
        matrix = X.toarray() if issparse(X) else np.asarray(X, dtype=float)
        dimension = min(matrix.shape)
        if dimension <= 1:
            return np.linalg.lstsq(matrix, y, rcond=None)[0]
        if not np.any(matrix):
            return np.zeros(matrix.shape[1], dtype=float)
        u, singular_values, vt = svds(
            matrix, k=dimension - 1, solver="arpack", tol=0, which="LM", random_state=0
        )
        if np.linalg.matrix_rank(matrix) > dimension - 1:
            return np.linalg.lstsq(matrix, y, rcond=None)[0]
        threshold = np.finfo(float).eps * max(matrix.shape) * singular_values.max()
        inverse_values = np.divide(
            1.0, singular_values, out=np.zeros_like(singular_values),
            where=singular_values > threshold
        )
        return vt.T @ (inverse_values * (u.T @ y))


class L2Regularization(LossFunction):

    def __init__(self, core_loss: LossFunction, mu_rate: float = 1.0,
                 analytic_solution_func: Callable[[np.ndarray, np.ndarray], np.ndarray] = None):
        self.core_loss = core_loss
        self.mu_rate = mu_rate

        # analytic_solution_func is meant to be passed separately, 
        # as it is not linear to core solution
    

    def gradient(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:

        core_part = self.core_loss.gradient(X, y, w)

        penalty_part = self.mu_rate * w

        return core_part + penalty_part
        # TODO: implement

    def loss(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
        return self.core_loss.loss(X, y, w) + self.mu_rate * np.dot(w, w) / 2



class CustomLinearRegression(LinearRegressionInterface):
    def __init__(
        self,
        optimizer: AbstractOptimizer,
        # l2_coef: float = 0.0,
        loss_function: LossFunction = MSELoss()
    ):
        self.optimizer = optimizer
        self.optimizer.set_model(self)

        # self.l2_coef = l2_coef
        self.loss_function = loss_function
        self.loss_history = []
        self.w = None
        self.X_train = None
        self.y_train = None
        

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        returns: np.ndarray, вектор \hat{y}
        """
        # TODO: реализовать функцию предсказания в линейной регрессии
        if self.w is None:
            raise ValueError("The model must be fitted before prediction")
        return X @ self.w

    def compute_gradients(self, X_batch: np.ndarray | None = None, y_batch: np.ndarray | None = None) -> np.ndarray:
        """
        returns: np.ndarray, градиент функции потерь при текущих весах (self.w)
        Если переданы аргументы, то градиент вычисляется по ним, иначе - по self.X_train и self.y_train
        """
        X_data = self.X_train if X_batch is None else X_batch
        y_data = self.y_train if y_batch is None else y_batch
        return self.loss_function.gradient(X_data, y_data, self.w)


    def compute_loss(self, X_batch: np.ndarray | None = None, y_batch: np.ndarray | None = None) -> float:
        """
        returns: np.ndarray, значение функции потерь при текущих весах (self.w) по self.X_train, self.y_train
        Если переданы аргументы, то градиент вычисляется по ним, иначе - по self.X_train и self.y_train
        """
        X_data = self.X_train if X_batch is None else X_batch
        y_data = self.y_train if y_batch is None else y_batch
        return self.loss_function.loss(X_data, y_data, self.w)


    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Инициирует обучение модели заданным функцией потерь и оптимизатором способом.
        
        X: np.ndarray, 
        y: np.ndarray
        """
        # TODO: реализовать обучение модели
        self.X_train, self.y_train = X, y

        self.y_train = np.asarray(y, dtype=float)
        self.w = np.zeros(X.shape[1], dtype=float)
        self.loss_history = []
        self.optimizer.optimize()


class LogCosh(LossFunction):
    def loss(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
        residual = X @ w - y
        return np.mean(np.logaddexp(residual, -residual) - np.log(2.0), axis=-1)

    def gradient(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
        coefficients = np.tanh(X @ w - y)
        if issparse(X) or X.ndim == 2:
            return np.asarray(X.T @ coefficients).reshape(-1) / X.shape[-2]
        return np.einsum("...nd,...n->...d", X, coefficients) / X.shape[-2]


class HuberLoss(LossFunction):
    def __init__(self, delta: float = 1.0):
        if delta <= 0:
            raise ValueError("delta must be positive")
        self.delta = delta

    def loss(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
        absolute_residual = np.abs(X @ w - y)
        quadratic = np.minimum(absolute_residual, self.delta)
        return np.mean(0.5 * quadratic ** 2 + self.delta * (absolute_residual - quadratic), axis=-1)

    def gradient(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
        coefficients = np.clip(X @ w - y, -self.delta, self.delta)
        if issparse(X) or X.ndim == 2:
            return np.asarray(X.T @ coefficients).reshape(-1) / X.shape[-2]
        return np.einsum("...nd,...n->...d", X, coefficients) / X.shape[-2]
