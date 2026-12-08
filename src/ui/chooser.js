// A dropdown for a long list of choices in sections. It opens above itself
// with a search field: typing keeps the choices whose text (or value) has it,
// without minding case or accents.

let nextId = 0;

function simplify(text) {
  return text
    .normalize('NFD')
    .replace(/\p{M}/gu, '')
    .toLowerCase();
}

export class Chooser {
  #onChoose;
  #button;
  #buttonText;
  #popup;
  #search;
  #list;
  /** [{title, className?, options: [{value, text, hint?}]}] */
  #sections = [];
  /** The options shown, in order, with their elements. */
  #shown = [];
  #active = -1;
  #value = null;

  constructor(container, onChoose) {
    this.#onChoose = onChoose;
    const id = `chooser-${nextId++}`;
    container.classList.add('chooser');

    this.#button = document.createElement('button');
    this.#button.type = 'button';
    this.#button.className = 'chooser-button';
    this.#button.setAttribute('aria-haspopup', 'listbox');
    this.#button.setAttribute('aria-expanded', 'false');
    // The container's label names the button and the list.
    const label = container.getAttribute('aria-labelledby');
    if (label) {
      this.#button.setAttribute('aria-labelledby', `${label} ${id}-value`);
    }
    this.#buttonText = document.createElement('span');
    this.#buttonText.id = `${id}-value`;
    const caret = document.createElement('neanes-icon');
    caret.setAttribute('name', 'caret-up-down');
    this.#button.append(this.#buttonText, caret);
    this.#button.addEventListener('click', () => (this.isOpen ? this.close() : this.open()));

    this.#popup = document.createElement('div');
    this.#popup.className = 'chooser-popup';
    this.#popup.hidden = true;
    this.#search = document.createElement('input');
    this.#search.type = 'search';
    this.#search.placeholder = 'Search…';
    this.#search.setAttribute('role', 'combobox');
    this.#search.setAttribute('aria-controls', `${id}-list`);
    this.#search.setAttribute('aria-autocomplete', 'list');
    this.#search.addEventListener('input', () => this.#render());
    this.#search.addEventListener('keydown', (event) => this.#onKey(event));
    this.#list = document.createElement('ul');
    this.#list.id = `${id}-list`;
    this.#list.setAttribute('role', 'listbox');
    // Keeps the focus in the search field.
    this.#list.addEventListener('pointerdown', (event) => event.preventDefault());
    this.#list.addEventListener('click', (event) => {
      const option = event.target.closest('[role="option"]');
      if (option) {
        this.#choose(this.#shown[Number(option.dataset.index)].option);
      }
    });
    this.#popup.append(this.#search, this.#list);
    container.append(this.#popup, this.#button);

    document.addEventListener('pointerdown', (event) => {
      if (this.isOpen && !container.contains(event.target)) {
        this.close();
      }
    });
  }

  get isOpen() {
    return !this.#popup.hidden;
  }

  set disabled(value) {
    this.#button.disabled = value;
    if (value) {
      this.close();
    }
  }

  setSections(sections) {
    this.#sections = sections;
    if (this.isOpen) {
      this.#render();
    }
  }

  /** Shows `value` as chosen, as `text` if it is in no section. */
  setValue(value, text) {
    this.#value = value;
    const option = this.#sections
      .flatMap((section) => section.options)
      .find((candidate) => candidate.value === value);
    this.#buttonText.textContent = option?.text ?? text;
  }

  open() {
    this.#popup.hidden = false;
    this.#button.setAttribute('aria-expanded', 'true');
    this.#search.value = '';
    this.#render();
    this.#search.focus();
  }

  close() {
    if (!this.isOpen) {
      return;
    }
    this.#popup.hidden = true;
    this.#button.setAttribute('aria-expanded', 'false');
  }

  #render() {
    const query = simplify(this.#search.value.trim());
    const items = [];
    this.#shown = [];
    for (const section of this.#sections) {
      const options = section.options.filter(
        (option) =>
          !query ||
          simplify(option.text).includes(query) ||
          simplify(option.value).includes(query),
      );
      if (!options.length) {
        continue;
      }
      if (section.title) {
        const heading = document.createElement('li');
        heading.className = 'chooser-heading';
        heading.setAttribute('role', 'presentation');
        heading.textContent = section.title;
        items.push(heading);
      }
      for (const option of options) {
        const element = document.createElement('li');
        element.setAttribute('role', 'option');
        element.id = `${this.#list.id}-${this.#shown.length}`;
        element.dataset.index = String(this.#shown.length);
        element.textContent = option.text;
        if (section.className) {
          element.classList.add(section.className);
        }
        if (option.hint) {
          element.title = option.hint;
        }
        element.setAttribute('aria-selected', String(option.value === this.#value));
        this.#shown.push({ option, element });
        items.push(element);
      }
    }
    if (!this.#shown.length) {
      const empty = document.createElement('li');
      empty.className = 'chooser-empty';
      empty.textContent = 'Nothing found';
      items.push(empty);
    }
    this.#list.replaceChildren(...items);
    // Searching starts at the best match; otherwise at the chosen value.
    const chosen = this.#shown.findIndex(({ option }) => option.value === this.#value);
    this.#setActive(query || chosen < 0 ? 0 : chosen);
  }

  #setActive(index) {
    this.#shown[this.#active]?.element.classList.remove('active');
    this.#active = Math.min(Math.max(index, 0), this.#shown.length - 1);
    const active = this.#shown[this.#active];
    if (active) {
      active.element.classList.add('active');
      active.element.scrollIntoView({ block: 'nearest' });
      this.#search.setAttribute('aria-activedescendant', active.element.id);
    } else {
      this.#search.removeAttribute('aria-activedescendant');
    }
  }

  #onKey(event) {
    const moves = { ArrowDown: 1, ArrowUp: -1, PageDown: 10, PageUp: -10 };
    if (event.key in moves) {
      event.preventDefault();
      this.#setActive(this.#active + moves[event.key]);
    } else if (event.key === 'Enter') {
      event.preventDefault();
      const active = this.#shown[this.#active];
      if (active) {
        this.#choose(active.option);
      }
    } else if (event.key === 'Escape') {
      event.preventDefault();
      event.stopPropagation();
      this.close();
      this.#button.focus();
    } else if (event.key === 'Tab') {
      this.close();
    }
  }

  #choose(option) {
    this.close();
    this.#button.focus();
    this.#onChoose(option.value);
  }
}
