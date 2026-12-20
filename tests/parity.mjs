import {readFileSync} from "node:fs";
import {Arena} from "../web/arena.mjs";

const config = JSON.parse(readFileSync(new URL("../web/arena.json", import.meta.url)));
const rounds = JSON.parse(readFileSync(0, "utf8"));
function snapshot(arena, reward) {
  return [
    reward, arena.tick, arena.seconds, arena.score, arena.difficulty, arena.movement,
    arena.edgeSteps, arena.longestIdle, Number(arena.hit), Number(arena.done), arena.rng,
    arena.spawnCount, arena.x, arena.y, arena.balls.length,
    ...arena.balls.flatMap(ball => [ball.x, ball.y, ball.vx, ball.vy, ball.radius]),
    ...arena.observation(true),
  ];
}
const result = rounds.map(({seed, actions, safe, max_seconds}) => {
  const arena = new Arena(config, seed, max_seconds);
  return [snapshot(arena, 0), ...actions.map(move => {
    if (safe) arena.balls = arena.balls.map(ball => ({...ball, radius: -config.playerRadius}));
    return snapshot(arena, arena.step(move));
  })];
});
console.log(JSON.stringify(result));
