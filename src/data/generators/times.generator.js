// Times tables as text. After training, prompt it with "7 x 8 =" and it answers:
// for a language model, the next token is the answer.
export function generate({ random, count }) {
  let text = "";
  for (let i = 0; i < count; i++) {
    const a = 1 + Math.floor(random() * 12);
    const b = 1 + Math.floor(random() * 12);
    text += `${a} x ${b} = ${a * b}\n`;
  }
  return text;
}
