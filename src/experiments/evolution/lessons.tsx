import type { LessonStep } from "../../learn/lessons";
import { useEvoProgress } from "./progress";

const gen = () => useEvoProgress.getState().generation;

export const evolvePlayer: LessonStep[] = [
  {
    title: "No answers, just a score",
    body: (
      <>
        <p>
          Sometimes nobody knows the right answer for each moment — only whether the result was good. <b>Neuroevolution</b> learns from that score alone.
        </p>
        <p>Each tile is one network playing the game. They all start as random networks.</p>
      </>
    ),
    target: "evo-population",
    view: { page: "evolution", section: "population" },
  },
  {
    title: "Let them play",
    body: <p>Every network plays one round. The environment gives each a <b>fitness</b> score — in Snake, the apples it eats.</p>,
    target: "evo-play",
    task: "Start evolution",
    done: () => gen() >= 1,
  },
  {
    title: "Survival of the fittest",
    body: (
      <p>
        After each round the best networks survive and are copied with small random changes (<b>mutations</b>). Bad changes die out, good ones spread. No gradients, no examples — just selection.
      </p>
    ),
    target: "evo-fitness",
    view: { page: "evolution", section: "champion" },
    task: "Wait for 10 generations",
    done: () => gen() >= 10,
  },
  {
    title: "Meet the champion",
    body: <p>The best network so far is kept as the champion. Watch it play a fresh round.</p>,
    target: "evo-champion",
    view: { page: "evolution", section: "champion" },
    task: "Replay the champion",
    done: () => useEvoProgress.getState().replays >= 1,
  },
  {
    title: "The network is a plug-in",
    body: (
      <>
        <p>
          The game is just code connected to the network: it decides what the network sees, what its outputs do, and how the <b>fitness</b> is scored. Snake is one example.
        </p>
        <p>Pick another environment — pole balancing or a target seeker — or write your own in the Code view. Anything that reports a fitness can be evolved.</p>
      </>
    ),
    target: "evo-environment",
    view: { page: "evolution", section: "setup" },
    task: "Switch to a different environment",
    done: () => useEvoProgress.getState().template !== "snake",
  },
];
