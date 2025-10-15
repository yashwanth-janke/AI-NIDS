import collections

def findMinimumIslands(grid: list[str]) -> int:
    if not grid or not grid[0]:
        return 0

    rows, cols = len(grid), len(grid[0])
    visited = set()
    island_count = 0

    for r in range(rows):
        for c in range(cols):
            if grid[r][c] == 'L' and (r, c) not in visited:
                island_count += 1
                bfs(r, c, rows, cols, grid, visited)

    return island_count


def bfs(r: int, c: int, rows: int, cols: int, grid: list[str], visited: set):
    q = collections.deque([(r, c)])
    visited.add((r, c))

    while q:
        row, col = q.popleft()
        directions = [(0, 1), (0, -1), (1, 0), (-1, 0)]

        for dr, dc in directions:
            nr, nc = row + dr, col + dc

            if (0 <= nr < rows and
                0 <= nc < cols and
                grid[nr][nc] != 'W' and
                (nr, nc) not in visited):
                
                visited.add((nr, nc))
                q.append((nr, nc))

