import { Workflow } from "lucide-react";
import { navigate } from "../../app/router";
import { assetActions } from "../../library/actions";

/* What the Lab can do with library assets: start a workflow that uses them. */

const openIn = async (template: string, node: string, prop: string, assetId: string) => {
  const { useLab } = await import("./store");
  useLab.getState().load(template);
  useLab.getState().setProp(node, prop, `library:${assetId}`);
  navigate("lab");
};

assetActions.register({
  id: "lab-examples",
  label: "Learn it in the Lab",
  icon: Workflow,
  kinds: ["dataset"],
  run: (a) => openIn("numbers", "data", "table", a.id),
});

assetActions.register({
  id: "lab-table-text",
  label: "Train a GPT on it in the Lab",
  icon: Workflow,
  kinds: ["dataset"],
  run: (a) => openIn("gpt", "text", "text", a.id),
});

assetActions.register({
  id: "lab-open",
  label: "Open in the Lab",
  icon: Workflow,
  kinds: ["network"],
  applies: (m) => m.format === "workflow",
  run: async (a) => {
    if (a.kind !== "network" || a.body.format !== "workflow") return;
    const { useLab } = await import("./store");
    useLab.getState().open(a.body.flow, a.body.weights);
    navigate("lab");
  },
});

assetActions.register({
  id: "lab-text",
  label: "Train a GPT on it in the Lab",
  icon: Workflow,
  kinds: ["text"],
  run: (a) => openIn("gpt", "text", "text", a.id),
});

assetActions.register({
  id: "lab-world",
  label: "Evolve a player in the Lab",
  icon: Workflow,
  kinds: ["code"],
  applies: (m) => m.role === "environment",
  run: (a) => openIn("snake", "world", "world", a.id),
});
