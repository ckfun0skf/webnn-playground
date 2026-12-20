import type { LessonStep } from "../../learn/lessons";
import { runtime } from "./runtime";
import { useLab } from "./store";

const epoch = () => runtime.session?.epoch ?? 0;
const lastOf = (a: number[] | undefined) => (a && a.length ? a[a.length - 1] : NaN);
const testAcc = () => lastOf(runtime.session?.history.testAcc);

export const insideNetwork: LessonStep[] = [
  {
    title: "Layers of neurons",
    body: (
      <>
        <p>
          On the left are the two inputs: a point’s <b>x</b> and <b>y</b>. Each hidden neuron mixes the numbers it receives and bends them through an <b>activation</b> function.
        </p>
        <p>Every tile shows what that neuron responds to across the whole plane — blue where it fires one way, orange the other.</p>
      </>
    ),
    target: "lab-network",
    view: { page: "lab", section: "network" },
    enter: () => useLab.getState().setUi({ running: false }),
  },
  {
    title: "An easy problem first",
    body: <p>The network must color each point by its class. Start with points inside versus outside a circle.</p>,
    target: "lab-data",
    view: { page: "lab", section: "setup" },
    task: "Pick the Circle dataset",
    done: () => useLab.getState().config.dataset === "circle",
  },
  {
    title: "Train",
    body: <p>Press play. Watch the tiles change: neurons that start as random stripes slowly turn into useful shapes.</p>,
    target: "lab-play",
    view: { page: "lab", section: "network" },
    task: "Train for 30 epochs",
    done: () => useLab.getState().config.dataset === "circle" && epoch() >= 30,
  },
  {
    title: "The decision",
    body: (
      <p>
        The background shows the network’s answer for every spot on the plane; the dots are the examples. Straight-line neurons combined together have carved out a circle.
      </p>
    ),
    target: "lab-output",
    view: { page: "lab", section: "output" },
  },
  {
    title: "A harder problem",
    body: <p>Two interleaved spirals are much harder: no single straight line separates them. The network needs to stack bends on bends.</p>,
    target: "lab-data",
    view: { page: "lab", section: "setup" },
    task: "Pick the Spiral dataset",
    done: () => useLab.getState().config.dataset === "spiral",
  },
  {
    title: "Depth pays off",
    body: (
      <p>
        Train again. If it gets stuck, add neurons or a layer — more neurons can draw more complicated shapes. Deeper layers build on the shapes earlier ones found.
      </p>
    ),
    target: "lab-network",
    view: { page: "lab", section: "network" },
    task: "Reach 90% test accuracy on the spiral",
    done: () => useLab.getState().config.dataset === "spiral" && testAcc() >= 0.9,
  },
];

export const overfitting: LessonStep[] = [
  {
    title: "Too few examples",
    body: (
      <p>
        This set-up has only a few, noisy examples and a big network. Half of the examples are held back as a <b>test set</b> the network never trains on.
      </p>
    ),
    target: "lab-data",
    view: { page: "lab", section: "setup" },
    enter: () => {
      useLab.getState().setUi({ running: false });
      useLab.getState().set({ dataset: "xor", points: 80, noise: 0.6, trainRatio: 0.5, hidden: [16, 16, 16].map((units) => ({ units, activation: "relu" })), l1: 0, l2: 0, dropout: 0 }, true);
    },
  },
  {
    title: "Train for a long time",
    body: <p>Press play and let it run. The network will fit its training examples better and better.</p>,
    target: "lab-play",
    task: "Train for 300 epochs",
    done: () => epoch() >= 300,
  },
  {
    title: "Two curves part ways",
    body: (
      <p>
        The training error keeps falling, but the <b>test</b> error stopped improving or even rose. The network is <b>memorizing</b> the noise in its examples instead of learning the real pattern. This is called <b>overfitting</b>.
      </p>
    ),
    target: "lab-metrics",
    view: { page: "lab", section: "metrics" },
  },
  {
    title: "See it",
    body: <p>Show the test points on the output plot: the network has drawn little islands around single training points — they don’t help with new ones.</p>,
    target: "lab-show-test",
    view: { page: "lab", section: "output" },
    task: "Turn on Show test data",
    done: () => useLab.getState().showTest,
  },
  {
    title: "The cure: more data",
    body: <p>The best fix for memorizing is more examples. Regularization (L2 penalty, dropout) and smaller networks help too.</p>,
    target: "lab-data",
    view: { page: "lab", section: "setup" },
    task: "Raise Points to 400 or more",
    done: () => useLab.getState().config.points >= 400,
  },
  {
    title: "Learning, not memorizing",
    body: <p>Train again and compare: now the test error follows the training error much more closely.</p>,
    target: "lab-metrics",
    view: { page: "lab", section: "metrics" },
    task: "Train for 150 epochs",
    done: () => useLab.getState().config.points >= 400 && epoch() >= 150,
  },
];
