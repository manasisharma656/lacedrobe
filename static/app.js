const grid = document.getElementById("grid");
const detail = document.getElementById("detail");
const itemsBox = document.getElementById("items");
const count = document.getElementById("count");

let pins = [];
let currentPin = null;
let latestRun = 0;
let gender = "Women";

function el(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text) element.textContent = text;
  return element;
}

// Switching pages
function show(name) {
  document.body.dataset.page = name;
  for (const page of document.querySelectorAll(".page")) {
    page.classList.toggle("active", page.id === name);
  }
  window.scrollTo(0, 0);
}

for (const button of document.querySelectorAll("button[data-page]")) {
  button.onclick = () => show(button.dataset.page);
}

// Splash screen
const splash = document.getElementById("splash");
const video = document.getElementById("splash-video");
const endSplash = () => splash.classList.add("hide");
video.onended = endSplash;
video.onerror = endSplash;
splash.onclick = endSplash;
setTimeout(endSplash, 6000);

// The board
document.getElementById("board-form").onsubmit = (event) => {
  event.preventDefault();
  loadBoard();
};

async function loadBoard() {
  const thisRun = ++latestRun;
  gender = document.querySelector("input[name=gender]:checked").value;
  show("results");
  closePin();
  grid.replaceChildren();
  count.textContent = "Loading...";

  let urls = [];
  try {
    urls = await (await fetch("/demo-pins")).json();
  } catch (error) {
    urls = [];
  }
  if (thisRun !== latestRun) return;
  if (!urls.length) {
    count.textContent = "No sample pins found";
    return;
  }

  pins = urls.map((url) => ({ url, items: null, failed: false }));
  pins.forEach((pin, index) => grid.appendChild(makeTile(pin, index)));
  updateCount();

  for (const pin of pins) {
    await evaluate(pin);
    if (thisRun !== latestRun) return;
    updateCount();
    if (currentPin === pin) renderItems(pin);
  }
}

function makeTile(pin, index) {
  const tile = el("button", "tile");
  tile.style.animationDelay = `${index * 90}ms`;
  const image = el("img");
  image.src = pin.url;
  image.alt = "Saved pin";
  tile.append(image, el("span", "", "SHOP"));
  tile.onclick = () => openPin(pin);
  return tile;
}

async function evaluate(pin) {
  try {
    const picture = await (await fetch(pin.url)).blob();
    const form = new FormData();
    form.append("file", picture, "pin.jpg");
    form.append("gender", gender);
    const response = await fetch("/match-outfit", { method: "POST", body: form });
    if (!response.ok) throw new Error();
    pin.items = (await response.json()).items;
  } catch (error) {
    pin.failed = true;
    pin.items = [];
  }
}

function updateCount() {
  const done = pins.filter((pin) => pin.items).length;
  const found = pins.reduce((total, pin) => total + (pin.items ? pin.items.length : 0), 0);
  count.textContent = done < pins.length
    ? `${pins.length} pins · reading ${done + 1}...`
    : `${pins.length} pins · ${found} found`;
}

// One pin
function openPin(pin) {
  currentPin = pin;
  grid.hidden = true;
  detail.hidden = false;
  document.getElementById("detail-image").src = pin.url;
  renderItems(pin);
  window.scrollTo(0, 0);
}

function closePin() {
  currentPin = null;
  grid.hidden = false;
  detail.hidden = true;
}

document.getElementById("back").onclick = closePin;

function renderItems(pin) {
  itemsBox.replaceChildren();
  if (!pin.items) return itemsBox.append(el("p", "", "Finding items..."));
  if (pin.failed) return itemsBox.append(el("p", "", "Could not read this pin."));
  if (!pin.items.length) return itemsBox.append(el("p", "", "No items found."));

  for (const item of pin.items) {
    const block = el("div", "item");
    const row = el("div", "row");
    for (const match of item.matches) {
      const card = el("div", "card");
      const image = el("img");
      image.src = match.image;
      image.alt = match.name;
      card.append(image, el("p", "", match.name));
      row.append(card);
    }

    const shops = el("div", "shops", "Shop this:");
    for (const link of item.shop_links) {
      const anchor = el("a", "", link.shop);
      anchor.href = link.url;
      anchor.target = "_blank";
      anchor.rel = "noopener";
      shops.append(anchor);
    }

    
    const label = el("span", "pill", item.item.split(",")[0]);
    block.append(label, el("p", "closest", "Closest we have"), row, shops);
    itemsBox.append(block);
  }
}