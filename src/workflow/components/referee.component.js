/** @type {import("../sdk").ComponentModule} */
export default {
  label: "Referee",
  category: "goal",
  summary: "Watches the screen and tells the workflow when a game starts, when it's over, and its score — so it can learn by neuroevolution.",
  inputs: [{ name: "screen", type: "image", label: "Screen" }],
  outputs: [],
  props: {
    still: { kind: "number", label: "Game over after", default: 0.6, min: 0.2, max: 5, step: 0.1, hint: "Seconds the screen must stay still to count as game over." },
  },
  create({ props }) {
    // A screen that stops changing means the game is over; one that starts changing again, a new
    // game. The score is how many seconds the game lasted. Edit a copy to read a score off the
    // screen instead: look at the pixels where your game shows it.
    let last = null;
    let changedAt = 0;
    let startedAt = 0;
    return {
      referee: true,
      outputs: {},
      info: [`game over: still ${props.still} s`, "score: seconds it lasted"],
      forward({ screen }, run) {
        const game = run.game;
        if (!game) return {};
        const px = screen.data;
        let diff = 0;
        if (last) for (let i = 0; i < px.length; i += 1) diff += Math.abs(px[i] - last[i]);
        // A little flicker from video compression doesn't count as movement.
        const moving = !last || diff / px.length > 0.002;
        last = px.slice();
        if (moving) changedAt = run.time;
        if (!game.playing && moving) {
          game.start();
          startedAt = run.time;
        } else if (game.playing && run.time - changedAt >= props.still) {
          game.over(changedAt - startedAt);
        }
        return {};
      },
    };
  },
};
