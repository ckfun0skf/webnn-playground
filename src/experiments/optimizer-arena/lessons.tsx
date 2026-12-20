import type { LessonStep } from "../../learn/lessons";
import { surfaces } from "./functions";
import { arena, useArena } from "./race";

const step = () => arena.race?.step ?? 0;
const sgd = () => arena.race?.racers.find((r) => r.id === "sgd");
const sgdLr = () => Number(useArena.getState().settings.sgd?.hyper.lr ?? 0);
const only = (ids: string[]) =>
  useArena.setState((s) => ({ settings: Object.fromEntries(Object.entries(s.settings).map(([k, v]) => [k, { ...v, enabled: ids.includes(k) }])), generation: s.generation + 1 }));

export const learningRate: LessonStep[] = [
  {
    title: "Learning is walking downhill",
    body: (
      <>
        <p>
          Imagine every possible setting of a network’s weights as a spot on a landscape, where height is the <b>error</b>. Training means finding a low spot.
        </p>
        <p>
          <b>Gradient descent</b> looks at the slope under its feet and takes a step downhill — over and over.
        </p>
      </>
    ),
    target: "arena-3d",
    view: { page: "arena", section: "3d" },
    enter: () => {
      const s = useArena.getState();
      s.setUi({ running: false });
      s.setSurface("ravine");
      only(["sgd"]);
    },
  },
  {
    title: "Take the steps",
    body: <p>One ball, plain gradient descent (SGD). Start it and watch it roll toward the bottom of the ravine.</p>,
    target: "arena-play",
    task: "Start the race and let it run 100 steps",
    done: () => step() >= 100,
  },
  {
    title: "The step size",
    body: (
      <p>
        How far each step goes is the <b>learning rate</b>. It is the most important setting in all of deep learning. Let’s see why — make it much bigger.
      </p>
    ),
    target: "arena-racers",
    view: { page: "arena", section: "racers" },
    task: "Raise SGD’s learning rate above 1",
    done: () => sgdLr() > 1,
  },
  {
    title: "Too big",
    body: <p>Run it again. With steps too large, the ball overshoots the valley, bounces from wall to wall and can fly off entirely: training “diverges”.</p>,
    target: "arena-contour",
    view: { page: "arena", section: "contour" },
    task: "Run the race until SGD bounces or flies off",
    done: () => sgdLr() > 1 && (step() >= 60 || !!sgd()?.diverged),
  },
  {
    title: "Too small",
    body: <p>Now go the other way. Tiny steps are safe, but the ball crawls and would need forever to arrive.</p>,
    target: "arena-racers",
    view: { page: "arena", section: "racers" },
    task: "Lower SGD’s learning rate below 0.02",
    done: () => sgdLr() < 0.02,
  },
  {
    title: "Just right",
    body: (
      <p>
        Real training is a search for the largest learning rate that stays stable. The <b>Model Builder</b>’s “learning speed” setting is exactly this number.
      </p>
    ),
    target: "arena-progress",
    view: { page: "arena", section: "progress" },
    enter: () => useArena.getState().setRacer("sgd", { hyper: { ...useArena.getState().settings.sgd.hyper, lr: surfaces.get("ravine").lr.sgd } }),
  },
];

export const optimizersLesson: LessonStep[] = [
  {
    title: "A treacherous valley",
    body: (
      <p>
        The <b>Rosenbrock</b> function has a long, curved, almost flat valley floor. Plain gradient descent struggles here, so smarter <b>optimizers</b> were invented.
      </p>
    ),
    target: "arena-3d",
    view: { page: "arena", section: "3d" },
    enter: () => {
      const s = useArena.getState();
      s.setUi({ running: false });
      s.setSurface("rosenbrock");
      only(["sgd", "momentum", "rmsprop", "adam"]);
    },
  },
  {
    title: "The race",
    body: <p>Four optimizers start from the same spot. Watch their paths on the map.</p>,
    target: "arena-contour",
    view: { page: "arena", section: "contour" },
    task: "Run the race for 400 steps",
    done: () => step() >= 400,
  },
  {
    title: "Momentum and Adam",
    body: (
      <>
        <p>
          <b>Momentum</b> remembers its recent direction, like a heavy ball, so it keeps rolling along the flat floor.
        </p>
        <p>
          <b>RMSProp</b> and <b>Adam</b> also adapt the step size for each direction separately. Adam is the default choice for most networks today.
        </p>
      </>
    ),
    target: "arena-progress",
    view: { page: "arena", section: "progress" },
  },
  {
    title: "Add a newcomer",
    body: <p>Lion is a recent optimizer that only looks at the sign of its update. Add it and race again.</p>,
    target: "arena-racers",
    view: { page: "arena", section: "racers" },
    task: "Enable Lion",
    done: () => !!useArena.getState().settings.lion?.enabled,
  },
];
