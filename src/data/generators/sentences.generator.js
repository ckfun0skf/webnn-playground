// Text from code: return a string, and a language model learns to write like it.
// A tiny grammar makes endless simple sentences with a few rules to discover.
const who = ["the cat", "the dog", "a bird", "my friend", "the robot", "a little fox"];
const does = ["sees", "likes", "chases", "finds", "draws", "follows"];
const what = ["the ball", "a red apple", "the moon", "a small box", "the river", "a green hat"];
const where = ["in the garden", "at night", "near the house", "every morning", "under the tree"];

export function generate({ random, count }) {
  const pick = (list) => list[Math.floor(random() * list.length)];
  let text = "";
  for (let i = 0; i < count; i++) {
    const s = `${pick(who)} ${pick(does)} ${pick(what)}${random() < 0.5 ? " " + pick(where) : ""}.`;
    text += s[0].toUpperCase() + s.slice(1) + "\n";
  }
  return text;
}
