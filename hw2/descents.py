import numpy as np
from abc import ABC, abstractmethod
from interfaces import LearningRateSchedule, AbstractOptimizer, LinearRegressionInterface


# ===== Learning Rate Schedules =====
class ConstantLR(LearningRateSchedule):
    def __init__(self, lr: float):
        self.lr = lr

    def get_lr(self, iteration: int) -> float:
        return self.lr


class TimeDecayLR(LearningRateSchedule):
    def __init__(self, lambda_: float = 1.0):
        self.s0 = 1
        self.p = 0.5
        self.lambda_ = lambda_

    def get_lr(self, iteration: int) -> float:
        """
        returns: float, learning rate для iteration шага обучения
        """
        return self.lambda_ * (self.s0 / (self.s0 + iteration)) ** self.p


# ===== Base Optimizer =====
class BaseDescent(AbstractOptimizer, ABC):
    """
    Оптимизатор, имплементирующий градиентный спуск.
    Ответственен только за имплементацию общего алгоритма спуска.
    Все его составные части (learning rate, loss function+regularization) находятся вне зоны ответственности этого класса (см. Single Responsibility Principle).
    """
    def __init__(self, 
                 lr_schedule: LearningRateSchedule = TimeDecayLR(), 
                 tolerance: float = 1e-6,
                 max_iter: int = 1000
                ):
        self.lr_schedule = lr_schedule
        self.tolerance = tolerance
        self.max_iter = max_iter

        self.iteration = 0
        self.model: LinearRegressionInterface = None

    @abstractmethod
    def _update_weights(self) -> np.ndarray:
        """
        Вычисляет обновление согласно конкретному алгоритму и обновляет веса модели, перезаписывая её атрибут.
        Не имеет прямого доступа к вычислению градиента в точке, для подсчета вызывает model.compute_gradients.

        returns: np.ndarray, w_{k+1} - w_k
        """
        pass

    def _step(self) -> np.ndarray:
        """
        Проводит один полный шаг интеративного алгоритма градиентного спуска

        returns: np.ndarray, w_{k+1} - w_k
        """
        delta = self._update_weights()
        self.iteration += 1
        return delta

    def optimize(self) -> None:
        """
        Оркестрирует весь алгоритм градиентного спуска.
        """
        self.iteration = 0
        self._reset_state()
        self.stop_reason = 'max_iter'
        self.last_update_norm_squared = np.inf
        loss_history = [self.model.compute_loss()]
        for _ in range(self.max_iter):
            delta = self._step()
            loss_history.append(self.model.compute_loss())
            self.last_update_norm_squared = float(np.sum(delta ** 2))
            if np.isnan(delta).any():
                self.stop_reason = 'nan'
                break
            if self.last_update_norm_squared < self.tolerance:
                self.stop_reason = 'tolerance'
                break
        self.model.loss_history = loss_history
        # в конце также приcваивает атрибуту модели полученный loss_history

    def _reset_state(self) -> None:
        pass


# ===== Specific Optimizers =====
class VanillaGradientDescent(BaseDescent):
    def _update_weights(self) -> np.ndarray:
        # Можно использовать атрибуты класса self.model
        X_train = self.model.X_train
        y_train = self.model.y_train
        # gradient = ...
        gradient = self.model.compute_gradients(X_train, y_train)
        delta = -self.lr_schedule.get_lr(self.iteration) * gradient
        self.model.w = self.model.w + delta
        return delta


class StochasticGradientDescent(BaseDescent):
    def __init__(self, *args, batch_size=32, **kwargs):
        super().__init__(*args, **kwargs)
        self.batch_size = batch_size

    def _update_weights(self) -> np.ndarray:
        # 1) выбрать случайный батч
        # 2) вычислить градиенты на батче
        # 3) обновить веса модели
        indices = np.random.randint(self.model.X_train.shape[0], size=self.batch_size)
        gradient = self.model.compute_gradients(
            self.model.X_train[indices], self.model.y_train[indices]
        )
        delta = -self.lr_schedule.get_lr(self.iteration) * gradient
        self.model.w = self.model.w + delta
        return delta


class SAGDescent(BaseDescent):
    def __init__(self, *args, batch_size=32, **kwargs):
        super().__init__(*args, **kwargs)
        self.grad_memory = None
        self.grad_sum = None
        self.avg_grad = None
        self.batch_size = batch_size

    def _reset_state(self) -> None:
        self.grad_memory = None
        self.grad_sum = None
        self.avg_grad = None

    def _update_weights(self) -> np.ndarray:
        X_train = self.model.X_train
        y_train = self.model.y_train
        num_objects, num_features = X_train.shape

        if self.grad_memory is None:
            self.grad_memory = np.zeros((num_objects, num_features))
            self.grad_sum = np.zeros(num_features)
            self.avg_grad = np.zeros(num_features)

        indices = np.random.choice(
            num_objects, size=min(self.batch_size, num_objects), replace=False
        )
        X_batch = X_train[indices]
        if hasattr(X_batch, "toarray"):
            X_batch = X_batch.toarray()
        gradients = self.model.compute_gradients(
            X_batch[:, None, :], y_train[indices, None]
        )
        self.grad_sum += np.sum(gradients - self.grad_memory[indices], axis=0)
        self.grad_memory[indices] = gradients
        self.avg_grad = self.grad_sum / num_objects
        delta = -self.lr_schedule.get_lr(self.iteration) * self.avg_grad
        self.model.w = self.model.w + delta
        return delta


class MomentumDescent(BaseDescent):
    def __init__(self,  *args, beta=0.9, **kwargs):
        super().__init__(*args, **kwargs)
        self.beta = beta
        self.velocity = None

    def _reset_state(self) -> None:
        self.velocity = None

    def _update_weights(self) -> np.ndarray:
        if self.velocity is None:
            self.velocity = np.zeros_like(self.model.w)
        gradient = self.model.compute_gradients()
        self.velocity = (
            self.beta * self.velocity
            + self.lr_schedule.get_lr(self.iteration) * gradient
        )
        delta = -self.velocity
        self.model.w = self.model.w + delta
        return delta


class Adam(BaseDescent):
    def __init__(self, *args, beta1=0.9, beta2=0.999, eps=1e-8, **kwargs):
        super().__init__(*args, **kwargs)
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = None
        self.v = None

    def _reset_state(self) -> None:
        self.m = None
        self.v = None

    def _update_weights(self) -> np.ndarray:
        if self.m is None:
            self.m = np.zeros_like(self.model.w)
            self.v = np.zeros_like(self.model.w)
        gradient = self.model.compute_gradients()
        self.m = self.beta1 * self.m + (1 - self.beta1) * gradient
        self.v = self.beta2 * self.v + (1 - self.beta2) * gradient ** 2
        m_hat = self.m / (1 - self.beta1 ** (self.iteration + 1))
        v_hat = self.v / (1 - self.beta2 ** (self.iteration + 1))
        delta = -self.lr_schedule.get_lr(self.iteration) * m_hat / (
            np.sqrt(v_hat) + self.eps
        )
        self.model.w = self.model.w + delta
        return delta


# ===== Non-iterative Algorithms ====
class AnalyticSolutionOptimizer(AbstractOptimizer):
    """
    Универсальный дамми-класс для вызова аналитических решений 
    """
    def __init__(self):
        self.model = None
    

    def optimize(self) -> None:
        """
        Определяет аналитическое решение и назначает его весам модели.
        """
        # не должна содержать непосредственных формул аналитического решения, за него ответственен другой объект
        initial_loss = self.model.compute_loss()
        self.model.w = self.model.loss_function.analytic_solution(
            self.model.X_train, self.model.y_train
        )
        self.model.loss_history = [initial_loss, self.model.compute_loss()]
