#!/usr/bin/env python3
"""Add reverse-proxy rewrites only to Git operations that contact the network."""
import os
import sys


def main():
    args = sys.argv[1:]
    index = 0
    while index < len(args) and args[index].startswith('-'):
        index += 2 if args[index] in {'-C', '-c', '--git-dir', '--work-tree', '--namespace'} else 1
    command = args[index:]
    network = bool(command) and (
        command[0] in {'clone', 'fetch', 'pull', 'submodule'}
        or (command[0] == 'ls-remote' and '--get-url' not in command)
        or command[:2] == ['remote', 'update']
    )
    environment = os.environ.copy()
    if network:
        count = int(environment.get('GIT_CONFIG_COUNT', '0'))
        options = [
            ('url.' + environment['DSNN_GIT_PROXY'] + '/https://github.com/.insteadOf', 'https://github.com/'),
            ('credential.helper', ''), ('http.extraHeader', ''),
        ]
        for key, value in options:
            environment[f'GIT_CONFIG_KEY_{count}'] = key
            environment[f'GIT_CONFIG_VALUE_{count}'] = value
            count += 1
        environment['GIT_CONFIG_COUNT'] = str(count)
    real = environment['DSNN_REAL_GIT']
    os.execve(real, [real, *args], environment)


if __name__ == '__main__':
    main()
