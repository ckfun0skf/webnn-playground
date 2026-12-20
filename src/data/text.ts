import { buildBpeTokenizer, buildWordTokenizer, type Tokenizer } from "./tokenize";
import { Registry, type Descriptor } from "../core/registry";
import { createRng } from "../core/tensor";

/* ------------------------------------------------------------------ */
/* Corpora                                                             */
/* ------------------------------------------------------------------ */

export interface CorpusDescriptor extends Descriptor {
  hint: string;
  /** Suggested probe text for the attention explorer. */
  probe: string;
  generate(): string;
}

export const corpora = new Registry<CorpusDescriptor>("corpus");

corpora.register({
  id: "rhymes",
  label: "Nursery rhymes",
  hint: "Public-domain verse — watch spelling, words, then lines emerge",
  probe: "Twinkle, twinkle, little star",
  generate: () => RHYMES,
});

corpora.register({
  id: "addition",
  label: "Addition",
  hint: "a+b=c for two-digit numbers — can attention learn to carry?",
  probe: "47+38=85\n12+",
  generate: () => {
    const rng = createRng(11);
    let s = "";
    for (let i = 0; i < 4000; i += 1) {
      const a = rng.int(100);
      const b = rng.int(100);
      s += `${a}+${b}=${a + b}\n`;
    }
    return s;
  },
});

corpora.register({
  id: "reverse",
  label: "Reverse strings",
  hint: "abcd>dcba — the model must attend backwards to copy",
  probe: "kfmqz>zqmfk\nbdah>",
  generate: () => {
    const rng = createRng(12);
    const letters = "abcdefghijklmnopqrstuvwxyz";
    let s = "";
    for (let i = 0; i < 3500; i += 1) {
      const n = 3 + rng.int(4);
      let w = "";
      for (let k = 0; k < n; k += 1) w += letters[rng.int(26)];
      s += `${w}>${[...w].reverse().join("")}\n`;
    }
    return s;
  },
});

corpora.register({
  id: "sort",
  label: "Sort digits",
  hint: "4172:1247 — sorting needs comparisons across the whole input",
  probe: "83619:13689\n5274:",
  generate: () => {
    const rng = createRng(13);
    let s = "";
    for (let i = 0; i < 3500; i += 1) {
      const n = 3 + rng.int(4);
      const d = Array.from({ length: n }, () => rng.int(10));
      s += `${d.join("")}:${[...d].sort().join("")}\n`;
    }
    return s;
  },
});

/* ------------------------------------------------------------------ */
/* Tokenizers                                                          */
/* ------------------------------------------------------------------ */

export type { Tokenizer } from "./tokenize";

export interface TokenizerOptions {
  /** Target vocabulary size, for tokenizers that learn their vocabulary. */
  vocabSize?: number;
}

export interface TokenizerDescriptor extends Descriptor {
  /** One plain sentence on how text is split. */
  hint: string;
  /** Whether `vocabSize` applies. */
  sized: boolean;
  build(corpus: string, options?: TokenizerOptions): Tokenizer;
}

export const tokenizers = new Registry<TokenizerDescriptor>("tokenizer");

tokenizers.register({
  id: "char",
  label: "Characters",
  hint: "Every letter, digit and symbol is one token. Tiny vocabulary, long sequences.",
  sized: false,
  build: (corpus) => {
    const vocab = [...new Set(corpus)].sort();
    const index = new Map(vocab.map((c, i) => [c, i]));
    return {
      vocab,
      encode: (text) => Int32Array.from([...text].filter((c) => index.has(c)), (c) => index.get(c)!),
      decode: (ids) => Array.from(ids, (i) => vocab[i] ?? "").join(""),
    };
  },
});

tokenizers.register({
  id: "bpe",
  label: "Subwords (BPE)",
  hint: "Starts from characters and keeps merging the most common pairs — the way GPT splits text.",
  sized: true,
  build: (corpus, o) => buildBpeTokenizer(corpus, o?.vocabSize ?? 256),
});

tokenizers.register({
  id: "word",
  label: "Words",
  hint: "Each common word is one token; rare words are spelled out letter by letter.",
  sized: true,
  build: (corpus, o) => buildWordTokenizer(corpus, o?.vocabSize ?? 256),
});

const RHYMES = `Twinkle, twinkle, little star,
How I wonder what you are!
Up above the world so high,
Like a diamond in the sky.
Twinkle, twinkle, little star,
How I wonder what you are!

Mary had a little lamb,
Its fleece was white as snow;
And everywhere that Mary went,
The lamb was sure to go.

Humpty Dumpty sat on a wall,
Humpty Dumpty had a great fall;
All the king's horses and all the king's men
Couldn't put Humpty together again.

Jack and Jill went up the hill
To fetch a pail of water;
Jack fell down and broke his crown,
And Jill came tumbling after.

Hey diddle diddle,
The cat and the fiddle,
The cow jumped over the moon;
The little dog laughed
To see such sport,
And the dish ran away with the spoon.

Baa, baa, black sheep,
Have you any wool?
Yes sir, yes sir,
Three bags full;
One for the master,
And one for the dame,
And one for the little boy
Who lives down the lane.

Little Miss Muffet
Sat on a tuffet,
Eating her curds and whey;
Along came a spider,
Who sat down beside her
And frightened Miss Muffet away.

Hickory, dickory, dock,
The mouse ran up the clock.
The clock struck one,
The mouse ran down,
Hickory, dickory, dock.

Little Bo-Peep has lost her sheep,
And doesn't know where to find them;
Leave them alone, and they'll come home,
Wagging their tails behind them.

Old King Cole was a merry old soul,
And a merry old soul was he;
He called for his pipe, and he called for his bowl,
And he called for his fiddlers three.

Rain, rain, go away,
Come again another day.

Little Boy Blue, come blow your horn,
The sheep's in the meadow, the cow's in the corn.
Where is the boy who looks after the sheep?
He's under a haystack, fast asleep.

Pease porridge hot,
Pease porridge cold,
Pease porridge in the pot,
Nine days old.

Sing a song of sixpence,
A pocket full of rye;
Four and twenty blackbirds,
Baked in a pie.
When the pie was opened,
The birds began to sing;
Wasn't that a dainty dish,
To set before the king?

Jack be nimble,
Jack be quick,
Jack jump over
The candlestick.

Hot cross buns!
Hot cross buns!
One a penny, two a penny,
Hot cross buns!

There was an old woman who lived in a shoe.
She had so many children, she didn't know what to do.

Diddle, diddle, dumpling, my son John,
Went to bed with his trousers on;
One shoe off, and one shoe on,
Diddle, diddle, dumpling, my son John.

Ring around the rosie,
A pocket full of posies,
Ashes! Ashes!
We all fall down.
`;
