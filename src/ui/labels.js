// The labels a sign can be given, named as Neanes names their neumes, in the
// editor's language. The OCR app gives the labels (RECOGNIZE's `labels`): the
// model's classes, the Neanes ID of each, and all Neanes IDs by kind. Neanes
// gives the names, by Neanes ID (neanes.i18n.neumeNames).

/** The choices that are not labels, as the protocol calls them. */
export const LYRIC = 'lyric';
export const IGNORE = 'ignore';

const CHOICE_TEXT = {
  [LYRIC]: 'Lyric text (remove)',
  [IGNORE]: 'Ignore (not a neume)',
};

export class Labels {
  /** Names by Neanes ID; empty until Neanes has given them. */
  names = {};
  /** RECOGNIZE's `labels`, or null before the first recognition. */
  labels = null;

  /** The Neanes ID a label stands for: its own for Neanes IDs. */
  neanesId(label) {
    return this.labels?.neanes_ids[label] ?? label;
  }

  /** What to show for a label, or for the lyric and ignore choices. */
  name(label) {
    return CHOICE_TEXT[label] ?? this.names[this.neanesId(label)] ?? label;
  }

  /**
   * The choices of the list, in sections: lyric text and ignore, then the
   * labels by the kind of Neanes sign, then the model's classes that are no
   * Neanes sign. Each is `{value, text}`; a label of a class the model has is
   * its class, so that the model's own label is used.
   */
  sections() {
    const { model, neanes, neanes_ids: ids, groups } = this.labels;
    const classOf = new Map();
    for (const [label, id] of Object.entries(ids)) {
      if (!classOf.has(id)) {
        classOf.set(id, label);
      }
    }
    const extra = new Set(Object.values(neanes).flat());
    const used = new Set();
    const sections = [{ title: null, values: [LYRIC, IGNORE] }];
    for (const [title, groupIds] of Object.entries(groups)) {
      const values = [];
      for (const id of groupIds) {
        const value = classOf.get(id) ?? (extra.has(id) ? id : null);
        if (value !== null && !used.has(value)) {
          used.add(value);
          values.push(value);
        }
      }
      if (values.length) {
        sections.push({ title, values });
      }
    }
    const others = model.filter((label) => !used.has(label));
    if (others.length) {
      sections.push({ title: 'Other model classes', values: others });
    }

    // Two labels can have one name (a sign above and below): then the label
    // tells them apart.
    const counts = new Map();
    for (const value of sections.flatMap((section) => section.values)) {
      const name = this.name(value);
      counts.set(name, (counts.get(name) ?? 0) + 1);
    }
    return sections.map(({ title, values }) => ({
      title,
      options: values.map((value) => ({ value, text: this.text(value, counts) })),
    }));
  }

  text(value, counts) {
    const name = this.name(value);
    return counts.get(name) > 1 ? `${name} (${this.neanesId(value)})` : name;
  }
}
