/** @type {import("../sdk").ComponentModule} */
export default {
  label: "Text",
  category: "text",
  summary: "A text to learn to write like.",
  inputs: [],
  outputs: [{ name: "text", type: "text", label: "Text" }],
  props: {
    text: { kind: "source", source: "text", label: "Text", default: "corpus:rhymes" },
  },
  create({ data }) {
    const text = data.text;
    if (!text || text.length < 50) throw new Error("Pick a text of at least 50 characters.");
    return {
      outputs: { text: { length: text.length } },
      data: { text },
      info: [`${text.length.toLocaleString()} characters`],
    };
  },
};
