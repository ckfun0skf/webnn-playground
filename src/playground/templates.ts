import blankSource from "./examples/blank.environment.js?raw";
import snakeSource from "./examples/snake.environment.js?raw";
import cartpoleSource from "./examples/cartpole.environment.js?raw";
import seekerSource from "./examples/seeker.environment.js?raw";
import pixelCatchSource from "./examples/pixel-catch.environment.js?raw";

export const PLAYGROUND_TEMPLATES = [
  {
    id: "blank",
    name: "Blank Playground",
    inputSize: 3,
    outputSize: 2,
    parameters: [],
    source: blankSource,
  },
  {
    id: "snake",
    name: "Snake Simulation",
    inputSize: 11,
    outputSize: 3,
    parameters: [
      { key: "maxStepWithoutApple", label: "Maximum steps without an apple", type: "number" as const, default: 144, min: 1, max: 10000, step: 1, description: "End the session after this many consecutive steps without eating an apple." },
      { key: "randomSeed", label: "Random seed", type: "randomSeed" as const, default: 42, description: "Shared seed across candidates within one generation." },
    ],
    source: snakeSource,
  },
  {
    id: "cartpole",
    name: "Pole balancing",
    inputSize: 4,
    outputSize: 2,
    parameters: [
      { key: "maxSteps", label: "Maximum steps", type: "number" as const, default: 500, min: 50, max: 5000, step: 50, description: "A session that balances this long ends with full marks." },
      { key: "randomSeed", label: "Random seed", type: "randomSeed" as const, default: 7, description: "Shared starting wobble for every candidate in a generation." },
    ],
    source: cartpoleSource,
  },
  {
    id: "seeker",
    name: "Target seeker",
    inputSize: 6,
    outputSize: 2,
    parameters: [
      { key: "maxSteps", label: "Maximum steps", type: "number" as const, default: 400, min: 50, max: 5000, step: 50, description: "Length of one session." },
      { key: "randomSeed", label: "Random seed", type: "randomSeed" as const, default: 3, description: "Shared target positions for every candidate in a generation." },
    ],
    source: seekerSource,
  },
  {
    id: "pixel-catch",
    name: "Pixel catch (screen only)",
    inputSize: 90,
    outputSize: 3,
    screen: { width: 9, height: 10 },
    parameters: [
      { key: "balls", label: "Balls per game", type: "number" as const, default: 12, min: 1, max: 100, step: 1, description: "The game ends after this many balls." },
      { key: "randomSeed", label: "Random seed", type: "randomSeed" as const, default: 5, description: "Where the balls fall: the same for every player in a generation." },
    ],
    source: pixelCatchSource,
  },
];
