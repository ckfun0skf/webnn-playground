import { Registry, type Descriptor } from "../registry";
import { crossEntropy, huberLoss, maeLoss, mseLoss, type Tensor } from "../tensor";

export type Task = "classification" | "regression";

export interface Targets {
  /** Integer class labels for classification. */
  classes?: Int32Array;
  /** Real-valued targets [N, outputs] for regression. */
  values?: Tensor;
}

export interface LossDescriptor extends Descriptor {
  task: Task;
  formula: string;
  compute(prediction: Tensor, targets: Targets): Tensor;
}

export const losses = new Registry<LossDescriptor>("loss");

losses.register({
  id: "cross-entropy",
  label: "Cross-entropy",
  task: "classification",
  formula: "−Σ y log softmax(z)",
  compute: (z, t) => crossEntropy(z, t.classes!),
});
losses.register({
  id: "cross-entropy-smooth",
  label: "Cross-entropy (smoothed 0.1)",
  task: "classification",
  formula: "label smoothing ε = 0.1",
  compute: (z, t) => crossEntropy(z, t.classes!, 0.1),
});
losses.register({ id: "mse", label: "Mean squared error", task: "regression", formula: "mean (ŷ − y)²", compute: (p, t) => mseLoss(p, t.values!) });
losses.register({ id: "mae", label: "Mean absolute error", task: "regression", formula: "mean |ŷ − y|", compute: (p, t) => maeLoss(p, t.values!) });
losses.register({ id: "huber", label: "Huber", task: "regression", formula: "quadratic near 0, linear beyond δ=1", compute: (p, t) => huberLoss(p, t.values!) });
